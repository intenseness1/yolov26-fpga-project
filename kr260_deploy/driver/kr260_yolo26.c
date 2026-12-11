// SPDX-License-Identifier: GPL-2.0
/* Unified KR260 Linux DMA driver for YOLO26n-seg FPGA accelerator:
 *   - yolo26n_seg_top             @ 0xA0000000 (150 MHz, HP0 + HP1)
 *   - mask_proto_gemm             @ 0xA0010000 (100 MHz, HP2)
 *   - mask_upsample_bin_optimized @ 0xA0020000 (100 MHz, HP2)
 *   - norm_quant_stream_optimized @ 0xA0030000 (100 MHz, HP2, optional)
 */
#include <linux/clk.h>
#include <linux/compat.h>
#include <linux/dma-mapping.h>
#include <linux/fs.h>
#include <linux/io.h>
#include <linux/iopoll.h>
#include <linux/kref.h>
#include <linux/ktime.h>
#include <linux/miscdevice.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/of.h>
#include <linux/of_address.h>
#include <linux/of_platform.h>
#include <linux/platform_device.h>
#include <linux/sizes.h>
#include <linux/slab.h>
#include <linux/uaccess.h>

#include "kr260_yolo26_uapi.h"

#define DEVICE_NAME   "kr260_yolo26"
#define CONTROL_SPAN  SZ_64K

#define AP_CTRL       0x00
#define GIE           0x04
#define IER           0x08
#define AP_RETURN     0x10
#define AP_START      BIT(0)
#define AP_DONE       BIT(1)
#define AP_IDLE       BIT(2)
#define AUTO_RESTART  BIT(7)

/* yolo26n_seg_top AXI-Lite offsets (from xyolo26n_seg_top_hw.h) */
#define YOLO_REG_ACT_DDR       0x10
#define YOLO_REG_OPS_U32       0x1c
#define YOLO_REG_WEIGHTS_256   0x28
#define YOLO_REG_WEIGHTS_DW    0x34
#define YOLO_REG_BIAS_FOLDED   0x40
#define YOLO_REG_REQUANT_M     0x4c
#define YOLO_REG_REQUANT_SHIFT 0x58
#define YOLO_REG_SILU_LUTS     0x64
#define YOLO_REG_RES_LUTS      0x70
#define YOLO_REG_NUM_OPS       0x7c

/* mask_proto_gemm / mask_upsample_bin_optimized offsets */
#define PP_REG_BUF0   0x18
#define PP_REG_BUF1   0x24
#define PP_REG_BUF2   0x30
#define PP_REG_COUNT  0x3c

/* norm_quant_stream_optimized offsets */
#define NQ_REG_INPUT  0x18
#define NQ_REG_GAIN   0x24
#define NQ_REG_ZP     0x2c
#define NQ_REG_R      0x34
#define NQ_REG_G      0x40
#define NQ_REG_B      0x4c

#define PIXELS_320         (320U * 320U)
#define PROTOTYPES_BYTES   (32U * 80U * 80U * 4U)
#define COEFF_STRIDE       (32U * 4U)
#define BOXES_STRIDE       (4U * 4U)
#define LOGITS_STRIDE      (80U * 80U * 4U)
#define MASKS_STRIDE       (320U * 320U)

#define DMA_ALIGNMENT  64
#define DDR_LOW_END    0x80000000ULL
#define DDR_HIGH_START 0x800000000ULL
#define DDR_HIGH_END   0x1000000000ULL
#define POLL_US        25
#define TIMEOUT_US     5000000

struct dma_buf {
	size_t bytes;
	void *cpu;
	dma_addr_t bus;
};

#define MAX_PERSIST_DETS 32U

enum yolo_buf_id {
	YB_ARENA, YB_OPS, YB_W256, YB_WDW, YB_BIAS,
	YB_REQM, YB_REQSH, YB_SILU, YB_RES, YB_COUNT,
};

struct kr260_yolo_dev {
	struct device *dev;
	struct miscdevice misc;
	struct kref refs;
	struct mutex lock_yolo;
	struct mutex lock_preproc;
	struct mutex lock_postproc;
	struct clk *clk_pl0;
	struct clk *clk_pl1;
	void __iomem *yolo;
	void __iomem *gemm;
	void __iomem *upsample;
	void __iomem *norm_quant; /* optional */
	struct dma_buf model_bufs[YB_COUNT];
	struct dma_buf pre_in, pre_r, pre_g, pre_b;
	struct dma_buf pp_proto, pp_coeff, pp_box, pp_logit, pp_mask;
	u32 num_ops;
	bool model_loaded;
	bool online;
};

static bool timed_out;

static bool ddr_contains(dma_addr_t bus, size_t bytes)
{
	u64 start = bus;
	return IS_ALIGNED(start, DMA_ALIGNMENT) &&
	       ((start < DDR_LOW_END && bytes <= DDR_LOW_END - start) ||
		(start >= DDR_HIGH_START && start < DDR_HIGH_END &&
		 bytes <= DDR_HIGH_END - start));
}

static void write_addr64(void __iomem *reg, dma_addr_t bus)
{
	writel(lower_32_bits(bus), reg);
	writel(upper_32_bits(bus), reg + 4);
}

static bool core_idle(void __iomem *core)
{
	u32 ctrl = readl(core + AP_CTRL);
	return (ctrl & AP_IDLE) && !(ctrl & (AP_START | AUTO_RESTART));
}

static int alloc_dma_buf(struct device *dev, struct dma_buf *b, size_t bytes)
{
	size_t sz = bytes ? bytes : 64;
	b->cpu = dma_alloc_coherent(dev, sz, &b->bus, GFP_KERNEL);
	if (!b->cpu)
		return -ENOMEM;
	if (!ddr_contains(b->bus, sz)) {
		dma_free_coherent(dev, sz, b->cpu, b->bus);
		b->cpu = NULL;
		return -ERANGE;
	}
	b->bytes = sz;
	return 0;
}

static void free_dma_buf(struct device *dev, struct dma_buf *b)
{
	if (b->cpu) {
		dma_free_coherent(dev, b->bytes, b->cpu, b->bus);
		b->cpu = NULL;
		b->bytes = 0;
		b->bus = 0;
	}
}

static void free_model_bufs(struct kr260_yolo_dev *yd)
{
	int i;
	for (i = 0; i < YB_COUNT; ++i)
		free_dma_buf(yd->dev, &yd->model_bufs[i]);
	yd->model_loaded = false;
	yd->num_ops = 0;
}

static int do_load_model(struct kr260_yolo_dev *yd, struct kr260_yolo_load *req)
{
	const struct {
		int id;
		u64 uptr;
		u32 len;
	} items[] = {
		{ YB_OPS,   req->ops_u32,       req->ops_bytes },
		{ YB_W256,  req->weights_256,   req->weights_256_bytes },
		{ YB_WDW,   req->weights_dw,    req->weights_dw_bytes },
		{ YB_BIAS,  req->bias_folded,   req->bias_bytes },
		{ YB_REQM,  req->requant_m,     req->requant_m_bytes },
		{ YB_REQSH, req->requant_shift, req->requant_shift_bytes },
		{ YB_SILU,  req->silu_luts,     req->silu_luts_bytes },
		{ YB_RES,   req->res_luts,      req->res_luts_bytes },
	};
	int i, ret;

	if (!yd->online)
		return -ENODEV;
	if (READ_ONCE(timed_out))
		return -ESHUTDOWN;
	if (!req->arena_bytes)
		return -EINVAL;

	free_model_bufs(yd);

	ret = alloc_dma_buf(yd->dev, &yd->model_bufs[YB_ARENA], req->arena_bytes);
	if (ret)
		return ret;
	memset(yd->model_bufs[YB_ARENA].cpu, 0, yd->model_bufs[YB_ARENA].bytes);

	for (i = 0; i < ARRAY_SIZE(items); ++i) {
		ret = alloc_dma_buf(yd->dev, &yd->model_bufs[items[i].id], items[i].len);
		if (ret) {
			free_model_bufs(yd);
			return ret;
		}
		if (items[i].len &&
		    copy_from_user(yd->model_bufs[items[i].id].cpu,
				   u64_to_user_ptr(items[i].uptr), items[i].len)) {
			free_model_bufs(yd);
			return -EFAULT;
		}
	}

	yd->num_ops = req->num_ops;
	yd->model_loaded = true;
	dma_wmb();
	return 0;
}

static int do_run_infer(struct kr260_yolo_dev *yd, struct kr260_yolo_infer *req)
{
	u32 ctrl, i;
	ktime_t t0;
	int ret;

	if (!yd->online || !yd->model_loaded)
		return -ENODEV;
	if (READ_ONCE(timed_out))
		return -ESHUTDOWN;
	if (req->num_outputs > KR260_MAX_OUTPUT_SLICES)
		return -EINVAL;
	if ((u64)req->input_byte_off + req->input_bytes > yd->model_bufs[YB_ARENA].bytes)
		return -EINVAL;
	if (!core_idle(yd->yolo))
		return -EBUSY;

	if (req->input_ptr && req->input_bytes) {
		if (copy_from_user((u8 *)yd->model_bufs[YB_ARENA].cpu + req->input_byte_off,
				   u64_to_user_ptr(req->input_ptr), req->input_bytes))
			return -EFAULT;
	}

	writel(0, yd->yolo + GIE);
	writel(0, yd->yolo + IER);
	write_addr64(yd->yolo + YOLO_REG_ACT_DDR,       yd->model_bufs[YB_ARENA].bus);
	write_addr64(yd->yolo + YOLO_REG_OPS_U32,       yd->model_bufs[YB_OPS].bus);
	write_addr64(yd->yolo + YOLO_REG_WEIGHTS_256,   yd->model_bufs[YB_W256].bus);
	write_addr64(yd->yolo + YOLO_REG_WEIGHTS_DW,    yd->model_bufs[YB_WDW].bus);
	write_addr64(yd->yolo + YOLO_REG_BIAS_FOLDED,   yd->model_bufs[YB_BIAS].bus);
	write_addr64(yd->yolo + YOLO_REG_REQUANT_M,     yd->model_bufs[YB_REQM].bus);
	write_addr64(yd->yolo + YOLO_REG_REQUANT_SHIFT, yd->model_bufs[YB_REQSH].bus);
	write_addr64(yd->yolo + YOLO_REG_SILU_LUTS,     yd->model_bufs[YB_SILU].bus);
	write_addr64(yd->yolo + YOLO_REG_RES_LUTS,      yd->model_bufs[YB_RES].bus);
	writel(yd->num_ops, yd->yolo + YOLO_REG_NUM_OPS);

	dma_wmb();
	t0 = ktime_get();
	writel(AP_START, yd->yolo + AP_CTRL);
	ret = readl_poll_timeout(yd->yolo + AP_CTRL, ctrl, ctrl & AP_DONE,
				 POLL_US, TIMEOUT_US);
	req->hw_time_us = (u32)ktime_to_us(ktime_sub(ktime_get(), t0));
	if (ret) {
		WRITE_ONCE(timed_out, true);
		__module_get(THIS_MODULE);
		dev_crit(yd->dev, "yolo26n_seg_top timed out; power cycle KR260\n");
		return ret;
	}
	dma_rmb();

	for (i = 0; i < req->num_outputs; ++i) {
		const struct kr260_tensor_slice *s = &req->outputs[i];
		if ((u64)s->arena_byte_off + s->num_bytes > yd->model_bufs[YB_ARENA].bytes)
			return -EINVAL;
		if (copy_to_user(u64_to_user_ptr(s->user_ptr),
				 (u8 *)yd->model_bufs[YB_ARENA].cpu + s->arena_byte_off,
				 s->num_bytes))
			return -EFAULT;
	}
	return 0;
}

static int do_run_preproc(struct kr260_yolo_dev *yd, struct kr260_yolo_preproc *req)
{
	u32 ctrl;
	ktime_t t0;
	int ret;

	if (!yd->online || !yd->norm_quant || !yd->pre_in.cpu)
		return -ENODEV;
	if (READ_ONCE(timed_out))
		return -ESHUTDOWN;
	if (!core_idle(yd->norm_quant))
		return -EBUSY;

	if (copy_from_user(yd->pre_in.cpu, u64_to_user_ptr(req->bgr_u32), PIXELS_320 * 4))
		return -EFAULT;

	writel(0, yd->norm_quant + GIE);
	writel(0, yd->norm_quant + IER);
	write_addr64(yd->norm_quant + NQ_REG_INPUT, yd->pre_in.bus);
	writel(req->gain_q24, yd->norm_quant + NQ_REG_GAIN);
	writel((u32)req->zero_point, yd->norm_quant + NQ_REG_ZP);
	write_addr64(yd->norm_quant + NQ_REG_R, yd->pre_r.bus);
	write_addr64(yd->norm_quant + NQ_REG_G, yd->pre_g.bus);
	write_addr64(yd->norm_quant + NQ_REG_B, yd->pre_b.bus);

	dma_wmb();
	t0 = ktime_get();
	writel(AP_START, yd->norm_quant + AP_CTRL);
	ret = readl_poll_timeout(yd->norm_quant + AP_CTRL, ctrl, ctrl & AP_DONE,
				 POLL_US, TIMEOUT_US);
	req->hw_time_us = (u32)ktime_to_us(ktime_sub(ktime_get(), t0));
	if (ret) {
		WRITE_ONCE(timed_out, true);
		__module_get(THIS_MODULE);
		dev_crit(yd->dev, "norm_quant timed out; power cycle KR260\n");
		return ret;
	}
	dma_rmb();
	req->hw_status = (s32)readl(yd->norm_quant + AP_RETURN);
	if (req->hw_status)
		return -EIO;

	if (copy_to_user(u64_to_user_ptr(req->out_r), yd->pre_r.cpu, PIXELS_320) ||
	    copy_to_user(u64_to_user_ptr(req->out_g), yd->pre_g.cpu, PIXELS_320) ||
	    copy_to_user(u64_to_user_ptr(req->out_b), yd->pre_b.cpu, PIXELS_320))
		return -EFAULT;
	return 0;
}

static int run_pp_core(void __iomem *core, dma_addr_t b0, dma_addr_t b1,
		       dma_addr_t b2, u32 count, s32 *hw_status)
{
	u32 ctrl;
	int ret;

	writel(0, core + GIE);
	writel(0, core + IER);
	write_addr64(core + PP_REG_BUF0, b0);
	write_addr64(core + PP_REG_BUF1, b1);
	write_addr64(core + PP_REG_BUF2, b2);
	writel(count, core + PP_REG_COUNT);
	dma_wmb();
	writel(AP_START, core + AP_CTRL);
	ret = readl_poll_timeout(core + AP_CTRL, ctrl, ctrl & AP_DONE,
				 POLL_US, TIMEOUT_US);
	if (ret)
		return ret;
	dma_rmb();
	*hw_status = (s32)readl(core + AP_RETURN);
	return *hw_status ? -EIO : 0;
}

static int do_run_postproc(struct kr260_yolo_dev *yd, struct kr260_yolo_postproc *req)
{
	struct dma_buf d_proto = {}, d_coeff = {}, d_box = {}, d_logit = {}, d_mask = {};
	struct dma_buf *b_proto, *b_coeff, *b_box, *b_logit, *b_mask;
	bool use_persist = (req->count <= MAX_PERSIST_DETS) && yd->pp_proto.cpu;
	ktime_t t0;
	int ret = 0;

	if (!yd->online)
		return -ENODEV;
	if (!req->count)
		return 0;
	if (req->count > KR260_MAX_DETS)
		return -EINVAL;
	if (READ_ONCE(timed_out))
		return -ESHUTDOWN;
	if (!core_idle(yd->gemm) || !core_idle(yd->upsample))
		return -EBUSY;

	if (use_persist) {
		b_proto = &yd->pp_proto;
		b_coeff = &yd->pp_coeff;
		b_box   = &yd->pp_box;
		b_logit = &yd->pp_logit;
		b_mask  = &yd->pp_mask;
	} else {
		b_proto = &d_proto; b_coeff = &d_coeff; b_box = &d_box;
		b_logit = &d_logit; b_mask = &d_mask;
		ret = alloc_dma_buf(yd->dev, b_proto, PROTOTYPES_BYTES);
		if (!ret) ret = alloc_dma_buf(yd->dev, b_coeff, req->count * COEFF_STRIDE);
		if (!ret) ret = alloc_dma_buf(yd->dev, b_box,   req->count * BOXES_STRIDE);
		if (!ret) ret = alloc_dma_buf(yd->dev, b_logit, req->count * LOGITS_STRIDE);
		if (!ret) ret = alloc_dma_buf(yd->dev, b_mask,  req->count * MASKS_STRIDE);
		if (ret)
			goto cleanup;
	}

	if (copy_from_user(b_proto->cpu, u64_to_user_ptr(req->prototypes), PROTOTYPES_BYTES) ||
	    copy_from_user(b_coeff->cpu, u64_to_user_ptr(req->coefficients), req->count * COEFF_STRIDE) ||
	    copy_from_user(b_box->cpu,   u64_to_user_ptr(req->boxes), req->count * BOXES_STRIDE)) {
		ret = -EFAULT;
		goto cleanup;
	}

	t0 = ktime_get();
	ret = run_pp_core(yd->gemm, b_proto->bus, b_coeff->bus, b_logit->bus,
			  req->count, &req->hw_status);
	if (ret == -ETIMEDOUT)
		goto quarantine;
	if (ret)
		goto cleanup;

	ret = run_pp_core(yd->upsample, b_logit->bus, b_box->bus, b_mask->bus,
			  req->count, &req->hw_status);
	req->hw_time_us = (u32)ktime_to_us(ktime_sub(ktime_get(), t0));
	if (ret == -ETIMEDOUT)
		goto quarantine;
	if (ret)
		goto cleanup;

	if (copy_to_user(u64_to_user_ptr(req->masks), b_mask->cpu, req->count * MASKS_STRIDE))
		ret = -EFAULT;

cleanup:
	if (!use_persist) {
		free_dma_buf(yd->dev, &d_proto);
		free_dma_buf(yd->dev, &d_coeff);
		free_dma_buf(yd->dev, &d_box);
		free_dma_buf(yd->dev, &d_logit);
		free_dma_buf(yd->dev, &d_mask);
	}
	return ret;

quarantine:
	WRITE_ONCE(timed_out, true);
	__module_get(THIS_MODULE);
	dev_crit(yd->dev, "postproc timed out; power cycle KR260\n");
	return ret;
}

static void free_yd(struct kref *ref)
{
	kfree(container_of(ref, struct kr260_yolo_dev, refs));
}

static int yolo_open(struct inode *inode, struct file *file)
{
	struct kr260_yolo_dev *yd = container_of(file->private_data, struct kr260_yolo_dev, misc);
	kref_get(&yd->refs);
	file->private_data = yd;
	return nonseekable_open(inode, file);
}

static int yolo_release(struct inode *inode, struct file *file)
{
	struct kr260_yolo_dev *yd = file->private_data;
	kref_put(&yd->refs, free_yd);
	return 0;
}

static long yolo_ioctl(struct file *file, unsigned int cmd, unsigned long arg)
{
	struct kr260_yolo_dev *yd = file->private_data;
	void __user *uarg = (void __user *)arg;

	switch (cmd) {
	case KR260_YOLO_LOAD_MODEL: {
		struct kr260_yolo_load req;
		if (copy_from_user(&req, uarg, sizeof(req)))
			return -EFAULT;
		mutex_lock(&yd->lock_yolo);
		req.result = do_load_model(yd, &req);
		mutex_unlock(&yd->lock_yolo);
		return copy_to_user(uarg, &req, sizeof(req)) ? -EFAULT : 0;
	}
	case KR260_YOLO_RUN_INFER: {
		struct kr260_yolo_infer req;
		if (copy_from_user(&req, uarg, sizeof(req)))
			return -EFAULT;
		mutex_lock(&yd->lock_yolo);
		req.result = do_run_infer(yd, &req);
		mutex_unlock(&yd->lock_yolo);
		return copy_to_user(uarg, &req, sizeof(req)) ? -EFAULT : 0;
	}
	case KR260_YOLO_RUN_PREPROC: {
		struct kr260_yolo_preproc req;
		if (copy_from_user(&req, uarg, sizeof(req)))
			return -EFAULT;
		mutex_lock(&yd->lock_preproc);
		req.result = do_run_preproc(yd, &req);
		mutex_unlock(&yd->lock_preproc);
		return copy_to_user(uarg, &req, sizeof(req)) ? -EFAULT : 0;
	}
	case KR260_YOLO_RUN_POSTPROC: {
		struct kr260_yolo_postproc req;
		if (copy_from_user(&req, uarg, sizeof(req)))
			return -EFAULT;
		mutex_lock(&yd->lock_postproc);
		req.result = do_run_postproc(yd, &req);
		mutex_unlock(&yd->lock_postproc);
		return copy_to_user(uarg, &req, sizeof(req)) ? -EFAULT : 0;
	}
	default:
		return -ENOTTY;
	}
}

static int yolo_mmap(struct file *file, struct vm_area_struct *vma)
{
	struct kr260_yolo_dev *yd = file->private_data;
	unsigned long size = vma->vm_end - vma->vm_start;
	int ret;

	mutex_lock(&yd->lock_yolo);
	if (!yd->model_loaded || !yd->model_bufs[YB_ARENA].cpu ||
	    size > PAGE_ALIGN(yd->model_bufs[YB_ARENA].bytes)) {
		mutex_unlock(&yd->lock_yolo);
		return -EINVAL;
	}
	vma->vm_pgoff = 0;
	ret = dma_mmap_coherent(yd->dev, vma, yd->model_bufs[YB_ARENA].cpu,
				yd->model_bufs[YB_ARENA].bus,
				yd->model_bufs[YB_ARENA].bytes);
	mutex_unlock(&yd->lock_yolo);
	return ret;
}

static const struct file_operations yolo_fops = {
	.owner          = THIS_MODULE,
	.open           = yolo_open,
	.release        = yolo_release,
	.mmap           = yolo_mmap,
	.unlocked_ioctl = yolo_ioctl,
#ifdef CONFIG_COMPAT
	.compat_ioctl   = compat_ptr_ioctl,
#endif
};

static void put_yd(void *data)
{
	struct kr260_yolo_dev *yd = data;
	kref_put(&yd->refs, free_yd);
}

static void unreg_misc(void *data)
{
	struct kr260_yolo_dev *yd = data;
	misc_deregister(&yd->misc);
	mutex_lock(&yd->lock_yolo);
	mutex_lock(&yd->lock_preproc);
	mutex_lock(&yd->lock_postproc);
	yd->online = false;
	if (!READ_ONCE(timed_out)) {
		free_model_bufs(yd);
		free_dma_buf(yd->dev, &yd->pre_in);
		free_dma_buf(yd->dev, &yd->pre_r);
		free_dma_buf(yd->dev, &yd->pre_g);
		free_dma_buf(yd->dev, &yd->pre_b);
		free_dma_buf(yd->dev, &yd->pp_proto);
		free_dma_buf(yd->dev, &yd->pp_coeff);
		free_dma_buf(yd->dev, &yd->pp_box);
		free_dma_buf(yd->dev, &yd->pp_logit);
		free_dma_buf(yd->dev, &yd->pp_mask);
	}
	mutex_unlock(&yd->lock_postproc);
	mutex_unlock(&yd->lock_preproc);
	mutex_unlock(&yd->lock_yolo);
}

static void release_clks(void *data)
{
	struct kr260_yolo_dev *yd = data;
	if (READ_ONCE(timed_out))
		return;
	if (yd->clk_pl1) { clk_disable_unprepare(yd->clk_pl1); clk_put(yd->clk_pl1); }
	if (yd->clk_pl0) { clk_disable_unprepare(yd->clk_pl0); clk_put(yd->clk_pl0); }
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
	ready = READ_ONCE(afi->dev.driver) != NULL;
	put_device(&afi->dev);
	return ready ? 0 : -EPROBE_DEFER;
}

static void __iomem *map_named(struct platform_device *pdev, const char *name, bool optional)
{
	struct resource *res = platform_get_resource_byname(pdev, IORESOURCE_MEM, name);
	if (!res)
		return optional ? NULL : ERR_PTR(-EINVAL);
	if (resource_size(res) != CONTROL_SPAN)
		return ERR_PTR(-EINVAL);
	return devm_ioremap_resource(&pdev->dev, res);
}

static int yolo_probe(struct platform_device *pdev)
{
	struct device *dev = &pdev->dev;
	struct kr260_yolo_dev *yd;
	int ret;

	if (READ_ONCE(timed_out))
		return -ESHUTDOWN;
	ret = check_afi(dev);
	if (ret)
		return ret;
	if (device_iommu_mapped(dev))
		return -EOPNOTSUPP;
	ret = dma_set_mask_and_coherent(dev, DMA_BIT_MASK(36));
	if (ret)
		return ret;

	yd = kzalloc(sizeof(*yd), GFP_KERNEL);
	if (!yd)
		return -ENOMEM;
	kref_init(&yd->refs);
	mutex_init(&yd->lock_yolo);
	mutex_init(&yd->lock_preproc);
	mutex_init(&yd->lock_postproc);
	yd->dev = dev;
	ret = devm_add_action_or_reset(dev, put_yd, yd);
	if (ret)
		return ret;

	yd->yolo     = map_named(pdev, "yolo", false);
	if (IS_ERR(yd->yolo)) return PTR_ERR(yd->yolo);
	yd->gemm     = map_named(pdev, "gemm", false);
	if (IS_ERR(yd->gemm)) return PTR_ERR(yd->gemm);
	yd->upsample = map_named(pdev, "upsample", false);
	if (IS_ERR(yd->upsample)) return PTR_ERR(yd->upsample);
	yd->norm_quant = map_named(pdev, "norm_quant", true);
	if (IS_ERR(yd->norm_quant)) return PTR_ERR(yd->norm_quant);

	yd->clk_pl0 = clk_get(dev, "pl0");
	if (IS_ERR(yd->clk_pl0)) return PTR_ERR(yd->clk_pl0);
	yd->clk_pl1 = clk_get(dev, "pl1");
	if (IS_ERR(yd->clk_pl1)) { clk_put(yd->clk_pl0); return PTR_ERR(yd->clk_pl1); }
	ret = clk_prepare_enable(yd->clk_pl0);
	if (ret) { clk_put(yd->clk_pl1); clk_put(yd->clk_pl0); return ret; }
	ret = clk_prepare_enable(yd->clk_pl1);
	if (ret) { clk_disable_unprepare(yd->clk_pl0); clk_put(yd->clk_pl1); clk_put(yd->clk_pl0); return ret; }
	ret = devm_add_action_or_reset(dev, release_clks, yd);
	if (ret)
		return ret;

	dev_info(dev, "kr260_yolo26 online: PL0=%lu Hz, PL1=%lu Hz, preproc=%s\n",
		 clk_get_rate(yd->clk_pl0), clk_get_rate(yd->clk_pl1),
		 yd->norm_quant ? "fpga" : "cpu");

	/* Pre-allocate persistent preproc & postproc DMA buffers (zero per-frame alloc) */
	if (yd->norm_quant) {
		ret = alloc_dma_buf(dev, &yd->pre_in, PIXELS_320 * 4);
		if (!ret) ret = alloc_dma_buf(dev, &yd->pre_r, PIXELS_320);
		if (!ret) ret = alloc_dma_buf(dev, &yd->pre_g, PIXELS_320);
		if (!ret) ret = alloc_dma_buf(dev, &yd->pre_b, PIXELS_320);
		if (ret) return ret;
	}
	ret = alloc_dma_buf(dev, &yd->pp_proto, PROTOTYPES_BYTES);
	if (!ret) ret = alloc_dma_buf(dev, &yd->pp_coeff, MAX_PERSIST_DETS * COEFF_STRIDE);
	if (!ret) ret = alloc_dma_buf(dev, &yd->pp_box,   MAX_PERSIST_DETS * BOXES_STRIDE);
	if (!ret) ret = alloc_dma_buf(dev, &yd->pp_logit, MAX_PERSIST_DETS * LOGITS_STRIDE);
	if (!ret) ret = alloc_dma_buf(dev, &yd->pp_mask,  MAX_PERSIST_DETS * MASKS_STRIDE);
	if (ret)
		return ret;

	yd->misc.minor  = MISC_DYNAMIC_MINOR;
	yd->misc.name   = DEVICE_NAME;
	yd->misc.fops   = &yolo_fops;
	yd->misc.parent = dev;
	yd->misc.mode   = 0660;
	yd->online      = true;
	ret = misc_register(&yd->misc);
	if (ret)
		return ret;
	return devm_add_action_or_reset(dev, unreg_misc, yd);
}

static const struct of_device_id yolo_match[] = {
	{ .compatible = "eecs298,kr260-yolo26" },
	{ }
};
MODULE_DEVICE_TABLE(of, yolo_match);

static struct platform_driver yolo_driver = {
	.probe = yolo_probe,
	.driver = {
		.name = DEVICE_NAME,
		.of_match_table = yolo_match,
		.suppress_bind_attrs = true,
	},
};
module_platform_driver(yolo_driver);

MODULE_LICENSE("GPL");
MODULE_DESCRIPTION("KR260 unified YOLO26n-seg INT8 FPGA accelerator driver");
