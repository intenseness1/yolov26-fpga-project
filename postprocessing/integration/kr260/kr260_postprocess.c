// SPDX-License-Identifier: GPL-2.0
#include <linux/clk.h>
#include <linux/compat.h>
#include <linux/dma-mapping.h>
#include <linux/fs.h>
#include <linux/io.h>
#include <linux/iopoll.h>
#include <linux/kref.h>
#include <linux/miscdevice.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/of.h>
#include <linux/of_address.h>
#include <linux/of_platform.h>
#include <linux/platform_device.h>
#include <linux/sizes.h>
#include <linux/slab.h>
#include <linux/uaccess.h>

#include "kr260_postprocess_uapi.h"

#define DEVICE_NAME "kr260_postprocess"
#define GEMM_BASE 0xa0000000ULL
#define UPSAMPLE_BASE 0xa0010000ULL
#define CONTROL_SPAN SZ_64K
#define PL_CLOCK_HZ 100000000UL
#define PL_CLOCK_MIN_HZ 99900000UL

/* Vitis 2026.1 exports xmask_proto_gemm_hw.h and
 * xmask_upsample_bin_optimized_hw.h. Both define this AXI-Lite layout.
 * The three address arguments each have a low word and a high word (+4).
 */
#define AP_CTRL 0x00
#define GIE 0x04
#define IER 0x08
#define AP_RETURN 0x10
#define BUFFER0 0x18
#define BUFFER1 0x24
#define BUFFER2 0x30
#define COUNT 0x3c
#define AP_START BIT(0)
#define AP_DONE BIT(1)
#define AP_IDLE BIT(2)
#define AUTO_RESTART BIT(7)

#define MAX_COUNT 300U
#define PROTOTYPES_BYTES (32U * 80 * 80 * 4)
#define COEFFICIENTS_STRIDE (32U * 4)
#define BOXES_STRIDE (4U * 4)
#define LOGITS_STRIDE (80U * 80 * 4)
#define MASKS_STRIDE (320U * 320)
#define DMA_ALIGNMENT 64
#define DDR_LOW_END 0x80000000ULL
#define DDR_HIGH_START 0x800000000ULL
#define DDR_HIGH_END 0x1000000000ULL
#define POLL_US 50
#define TIMEOUT_US 5000000

enum buffer_index {
	PROTOTYPES, COEFFICIENTS, BOXES, LOGITS, MASKS, BUFFER_COUNT,
};

struct dma_buffer {
	size_t bytes;
	void *cpu;
	dma_addr_t bus;
};

struct postprocess {
	struct device *dev;
	struct miscdevice misc;
	struct kref refs;
	struct mutex lock;
	struct clk *clock;
	void __iomem *gemm;
	void __iomem *upsample;
	bool online;
};

/* This driver binds one fixed pair of MMIO windows. Retain this state across
 * an overlay detach after timeout. Closing the device cannot stop a PL master.
 */
static bool timed_out;

static bool ddr_contains(dma_addr_t bus, size_t bytes)
{
	u64 start = bus;

	return IS_ALIGNED(start, DMA_ALIGNMENT) &&
	       ((start < DDR_LOW_END && bytes <= DDR_LOW_END - start) ||
		(start >= DDR_HIGH_START && start < DDR_HIGH_END &&
		 bytes <= DDR_HIGH_END - start));
}

static bool idle(void __iomem *core)
{
	/* This also consumes AP_DONE left by earlier activity. */
	u32 ctrl = readl(core + AP_CTRL);

	return (ctrl & AP_IDLE) && !(ctrl & (AP_START | AUTO_RESTART));
}

static void write_address(void __iomem *addr, dma_addr_t bus)
{
	writel(lower_32_bits(bus), addr);
	writel(upper_32_bits(bus), addr + 4);
}

static int run_core(void __iomem *core, dma_addr_t first, dma_addr_t second,
		    dma_addr_t third, struct kr260_postprocess_run *run)
{
	u32 ctrl;
	int ret;

	writel(0, core + GIE);
	writel(0, core + IER);
	write_address(core + BUFFER0, first);
	write_address(core + BUFFER1, second);
	write_address(core + BUFFER2, third);
	writel(run->count, core + COUNT);

	/* Order CPU input writes and the GEMM-to-upsample DDR handoff. */
	dma_wmb();
	writel(AP_START, core + AP_CTRL);
	ret = readl_poll_timeout(core + AP_CTRL, ctrl, ctrl & AP_DONE,
				 POLL_US, TIMEOUT_US);
	if (ret)
		return ret;

	dma_rmb();
	run->hw_status = (s32)readl(core + AP_RETURN);
	return run->hw_status ? -EIO : 0;
}

static int run_pair(struct postprocess *pp, struct kr260_postprocess_run *run)
{
	struct dma_buffer buffers[BUFFER_COUNT] = {
		[PROTOTYPES] = { .bytes = PROTOTYPES_BYTES },
		[COEFFICIENTS] = { .bytes = run->count * COEFFICIENTS_STRIDE },
		[BOXES] = { .bytes = run->count * BOXES_STRIDE },
		[LOGITS] = { .bytes = run->count * LOGITS_STRIDE },
		[MASKS] = { .bytes = run->count * MASKS_STRIDE },
	};
	int i, ret;

	if (!pp->online)
		return -ENODEV;
	if (!run->count)
		return 0;
	if (READ_ONCE(timed_out))
		return -ESHUTDOWN;

	run->stage = KR260_STAGE_GEMM;
	if (!idle(pp->gemm))
		return -EBUSY;
	run->stage = KR260_STAGE_UPSAMPLE;
	if (!idle(pp->upsample))
		return -EBUSY;

	run->stage = KR260_STAGE_DMA;
	for (i = 0; i < BUFFER_COUNT; ++i) {
		struct dma_buffer *buf = &buffers[i];

		buf->cpu = dma_alloc_coherent(pp->dev, buf->bytes, &buf->bus,
					      GFP_KERNEL);
		if (!buf->cpu) {
			dev_err(pp->dev, "DMA allocation %d failed (%zu bytes)\n",
				i, buf->bytes);
			ret = -ENOMEM;
			goto release_buffers;
		}
		if (!ddr_contains(buf->bus, buf->bytes)) {
			dev_err(pp->dev, "DMA allocation %d outside HP0 DDR or unaligned\n", i);
			ret = -ERANGE;
			goto release_buffers;
		}
	}

	run->stage = KR260_STAGE_REQUEST;
	if (copy_from_user(buffers[PROTOTYPES].cpu, u64_to_user_ptr(run->prototypes),
			   buffers[PROTOTYPES].bytes) ||
	    copy_from_user(buffers[COEFFICIENTS].cpu, u64_to_user_ptr(run->coefficients),
			   buffers[COEFFICIENTS].bytes) ||
	    copy_from_user(buffers[BOXES].cpu, u64_to_user_ptr(run->boxes),
			   buffers[BOXES].bytes)) {
		ret = -EFAULT;
		goto release_buffers;
	}
	memset(buffers[MASKS].cpu, 0xa5, buffers[MASKS].bytes);

	run->stage = KR260_STAGE_GEMM;
	ret = run_core(pp->gemm, buffers[PROTOTYPES].bus, buffers[COEFFICIENTS].bus,
		       buffers[LOGITS].bus, run);
	if (ret == -ETIMEDOUT)
		goto quarantine;
	if (ret)
		goto release_buffers;

	run->stage = KR260_STAGE_UPSAMPLE;
	ret = run_core(pp->upsample, buffers[LOGITS].bus, buffers[BOXES].bus,
		       buffers[MASKS].bus, run);
	if (ret == -ETIMEDOUT)
		goto quarantine;
	if (ret)
		goto release_buffers;

	run->stage = KR260_STAGE_COPY_OUT;
	if (copy_to_user(u64_to_user_ptr(run->masks), buffers[MASKS].cpu,
			 buffers[MASKS].bytes))
		ret = -EFAULT;

release_buffers:
	for (i = 0; i < BUFFER_COUNT; ++i) {
		struct dma_buffer *buf = &buffers[i];

		if (buf->cpu)
			dma_free_coherent(pp->dev, buf->bytes, buf->cpu, buf->bus);
	}
	return ret;

quarantine:
	/* An unacknowledged transaction can still access every DMA allocation.
	 * Keep the memory allocated and prohibit all further submissions.
	 */
	WRITE_ONCE(timed_out, true);
	__module_get(THIS_MODULE);
	dev_crit(pp->dev, "stage %d timed out, DMA quarantined; power cycle KR260\n",
		 run->stage);
	return ret;
}

static void free_state(struct kref *ref)
{
	kfree(container_of(ref, struct postprocess, refs));
}

static int postprocess_open(struct inode *inode, struct file *file)
{
	struct postprocess *pp = container_of(file->private_data, struct postprocess, misc);

	kref_get(&pp->refs);
	file->private_data = pp;
	return nonseekable_open(inode, file);
}

static int postprocess_release(struct inode *inode, struct file *file)
{
	struct postprocess *pp = file->private_data;

	kref_put(&pp->refs, free_state);
	return 0;
}

static long postprocess_ioctl(struct file *file, unsigned int cmd, unsigned long arg)
{
	struct postprocess *pp = file->private_data;
	void __user *user_run = (void __user *)arg;
	struct kr260_postprocess_run run;

	if (cmd != KR260_POSTPROCESS_RUN)
		return -ENOTTY;
	if (copy_from_user(&run, user_run, sizeof(run)))
		return -EFAULT;

	run.stage = KR260_STAGE_REQUEST;
	run.hw_status = 0;
	if (run.count > MAX_COUNT) {
		run.result = -EINVAL;
	} else {
		mutex_lock(&pp->lock);
		run.result = run_pair(pp, &run);
		mutex_unlock(&pp->lock);
	}
	return copy_to_user(user_run, &run, sizeof(run)) ? -EFAULT : 0;
}

static const struct file_operations postprocess_fops = {
	.owner = THIS_MODULE,
	.open = postprocess_open,
	.release = postprocess_release,
	.unlocked_ioctl = postprocess_ioctl,
#ifdef CONFIG_COMPAT
	.compat_ioctl = compat_ptr_ioctl,
#endif
};

static void put_state(void *data)
{
	struct postprocess *pp = data;

	kref_put(&pp->refs, free_state);
}

static void unregister_device(void *data)
{
	struct postprocess *pp = data;

	misc_deregister(&pp->misc);
	mutex_lock(&pp->lock);
	pp->online = false;
	mutex_unlock(&pp->lock);
}

static void release_clock(void *data)
{
	struct postprocess *pp = data;

	if (READ_ONCE(timed_out))
		return;
	clk_disable_unprepare(pp->clock);
	clk_put(pp->clock);
}

static void __iomem *map_core(struct platform_device *pdev, const char *name,
			      resource_size_t base)
{
	struct resource *res = platform_get_resource_byname(pdev, IORESOURCE_MEM, name);

	if (!res || res->start != base || resource_size(res) != CONTROL_SPAN) {
		dev_err(&pdev->dev, "%s MMIO resource differs from the Vivado design\n", name);
		return ERR_PTR(-EINVAL);
	}
	return devm_ioremap_resource(&pdev->dev, res);
}

static int check_afi(struct device *dev)
{
	struct device_node *node;
	struct platform_device *afi;
	bool ready;

	node = of_parse_phandle(dev->of_node, "eecs298,afi", 0);
	if (!node)
		return -EINVAL;
	afi = of_find_device_by_node(node);
	of_node_put(node);
	if (!afi)
		return -EPROBE_DEFER;
	ready = device_is_bound(&afi->dev);
	put_device(&afi->dev);
	return ready ? 0 : -EPROBE_DEFER;
}

static int postprocess_probe(struct platform_device *pdev)
{
	struct device *dev = &pdev->dev;
	struct postprocess *pp;
	unsigned long rate;
	int ret;

	if (READ_ONCE(timed_out))
		return -ESHUTDOWN;
	ret = check_afi(dev);
	if (ret)
		return ret;
	if (device_iommu_mapped(dev)) {
		dev_err(dev, "this HP0 design requires a direct DDR DMA mapping\n");
		return -EOPNOTSUPP;
	}
	if (of_dma_is_coherent(dev->of_node)) {
		dev_err(dev, "HP0 is noncoherent; inspect the device-tree DMA properties\n");
		return -EINVAL;
	}
	ret = dma_set_mask_and_coherent(dev, DMA_BIT_MASK(36));
	if (ret) {
		dev_err(dev, "cannot configure DMA for the 36-bit HP0 DDR aperture\n");
		return ret;
	}

	pp = kzalloc(sizeof(*pp), GFP_KERNEL);
	if (!pp)
		return -ENOMEM;
	kref_init(&pp->refs);
	mutex_init(&pp->lock);
	pp->dev = dev;
	ret = devm_add_action_or_reset(dev, put_state, pp);
	if (ret)
		return ret;

	pp->gemm = map_core(pdev, "gemm", GEMM_BASE);
	if (IS_ERR(pp->gemm))
		return PTR_ERR(pp->gemm);
	pp->upsample = map_core(pdev, "upsample", UPSAMPLE_BASE);
	if (IS_ERR(pp->upsample))
		return PTR_ERR(pp->upsample);

	pp->clock = clk_get(dev, "pl");
	if (IS_ERR(pp->clock))
		return PTR_ERR(pp->clock);
	ret = clk_prepare_enable(pp->clock);
	if (ret) {
		clk_put(pp->clock);
		return ret;
	}
	ret = devm_add_action_or_reset(dev, release_clock, pp);
	if (ret)
		return ret;
	rate = clk_get_rate(pp->clock);
	if (rate < PL_CLOCK_MIN_HZ || rate > PL_CLOCK_HZ) {
		dev_err(dev, "expected 99.9-100 MHz on PL0, got %lu Hz\n", rate);
		return -EINVAL;
	}

	pp->misc.minor = MISC_DYNAMIC_MINOR;
	pp->misc.name = DEVICE_NAME;
	pp->misc.fops = &postprocess_fops;
	pp->misc.parent = dev;
	pp->misc.mode = 0600;
	pp->online = true;
	ret = misc_register(&pp->misc);
	if (ret)
		return ret;
	return devm_add_action_or_reset(dev, unregister_device, pp);
}

static const struct of_device_id postprocess_match[] = {
	{ .compatible = "eecs298,kr260-postprocess" },
	{ }
};
MODULE_DEVICE_TABLE(of, postprocess_match);

static struct platform_driver postprocess_driver = {
	.probe = postprocess_probe,
	.driver = {
		.name = DEVICE_NAME,
		.of_match_table = postprocess_match,
		.suppress_bind_attrs = true,
	},
};
module_platform_driver(postprocess_driver);

MODULE_LICENSE("GPL");
MODULE_DESCRIPTION("KR260 baseline mask GEMM and optimized binary mask upsample");
