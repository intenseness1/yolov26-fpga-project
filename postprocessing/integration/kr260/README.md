# KR260 post-processing smoke test

The ARM test feeds saved 320 × 320 YOLO26n-seg head outputs to baseline `mask_proto_gemm` and optimized `mask_upsample_bin_optimized`. It submits K=0, one real bus detection and then all five bus detections. K=0 uses null pointers and returns before DMA or MMIO. Each nonempty case compares every mask byte with the Python reference and stops at the first mismatch. The script reports detection index and canvas coordinates on a mismatch.

## Driver and hardware contract

The Vitis HLS 2026.1 exports supply `xmask_proto_gemm_hw.h` and `xmask_upsample_bin_optimized_hw.h` under `drivers/*/src/`. The Vivado design uses two 64 KiB AXI-Lite windows, DDR through `S_AXI_HP0_FPD` and a 10 ns target. AP_START is bit 0. AP_DONE is bit 1 and clears on read. AP_IDLE is bit 2. Auto-restart stays off.

| Register | Offset | Baseline GEMM at `0xA0000000` | Optimized upsample at `0xA0010000` |
|---|---:|---|---|
| AP_CTRL | `0x00` | Start/status | Start/status |
| AP_RETURN | `0x10` | Signed result | Signed result |
| Argument 0 | `0x18`, `0x1c` | Prototypes | Shared logits |
| Argument 1 | `0x24`, `0x28` | Coefficients | Canvas xyxy boxes |
| Argument 2 | `0x30`, `0x34` | Shared logits | Masks |
| Count | `0x3c` | K | K |

The platform driver maps both MMIO resources and uses `dma_alloc_coherent` for all five buffers on the noncoherent HP0 path. It copies tensors through a synchronous ioctl on `/dev/kr260_postprocess`, programs both words of each DMA address, and keeps the same logits allocation alive across both kernels. Buffers must be 64-byte aligned and fit entirely within one of the Vivado HP0 DDR apertures. The driver uses a 36-bit DMA mask for those apertures. The pointer registers themselves are 64 bits. The driver checks the AFI configuration driver has bound, checks the PL0 clock, and refuses an IOMMU mapping or a device tree that declares this path hardware-coherent.

The kernel owns the coherent allocations through completion. The driver serializes submissions and orders CPU inputs, the DDR handoff, and CPU output reads around the MMIO operations. Keep the caller's arrays valid and unchanged until the ioctl returns. A five-second timeout on either IP quarantines the associated DMA allocations and disables further nonzero submissions until a power cycle. Leave the overlay loaded after a timeout and power cycle the board. AP_DONE polling cannot recover an entire AXI bus transaction that hangs before a status read returns.

| Tensor | Tightly packed layout | Bytes |
|---|---|---:|
| Prototypes | Little-endian FP32 `[32,80,80]` | 819,200 |
| Coefficients | Little-endian FP32 `[K,32]` | 128 × K |
| Boxes | Little-endian FP32 canvas xyxy `[K,4]` | 16 × K |
| Logits | Little-endian FP32 `[K,80,80]` | 25,600 × K |
| Masks | uint8 row-major `[K,320,320]` | 102,400 × K |

## Rebuild the hardware and regenerate the fixtures

Use the Vitis HLS 2026.1 IP exports for both selected tops. Extract each IP ZIP so `component.xml` sits at `$VALIDATED_BUILD/<top>/solution/impl/ip/component.xml`. In a fresh writable build directory, using tcsh on Balboa, run the following.

```tcsh
source /ecelib/eceware/xilinx_2026.1/2026.1/Vivado/settings64.csh
setenv VALIDATED_BUILD /absolute/path/to/exported-ip-tree
vivado -mode batch -source /absolute/path/to/repo/postprocessing/integration/build_bitstream.tcl
```

Vivado validates the block design, runs implementation through bitstream generation, reports routed timing and writes `release/postprocess.bit` and `release/postprocess.xsa` after the setup and hold checks pass. For firmware packaging, run `bootgen -arch zynqmp -image bitstream.bif -process_bitstream bin -w on` in the release directory with the repository's `bitstream.bif` copied there. Compile `postprocess.dts` using `dtc -@ -I dts -O dtb -o postprocess.dtbo postprocess.dts`. The firmware directory has `postprocess.bit.bin`, `postprocess.dtbo` and `shell.json`.

Run `python /absolute/path/to/repo/postprocessing/generate_vectors.py /absolute/path/to/vectors` in the project's Python environment. The board needs Python 3.7+ and the three case directories `empty`, `bus_one`, `bus`, with only `prototypes.f32`, `coefficients.f32`, `boxes.f32` and `masks.u8` in each, plus `manifest.tsv` at the root. On the board, the script uses the standard library.

To prepare a transfer from the repository root on Linux, set `release` to the directory with both the Bootgen binary and compiled DTBO, and `vectors` to the generated fixtures.

```bash
release=/absolute/path/to/release
vectors=/absolute/path/to/vectors
src=postprocessing/integration/kr260
stage=$(mktemp -d)
bundle="$stage/kr260-arm-smoke"
mkdir -p "$bundle"/{driver,firmware,vectors}
cp "$src"/{Makefile,board_smoke.py,kr260_postprocess.c,kr260_postprocess_uapi.h} "$bundle/driver/"
cp "$src/README.md" "$bundle/"
cp "$release"/{postprocess.bit.bin,postprocess.dtbo} "$src/shell.json" "$bundle/firmware/"
cp "$vectors/manifest.tsv" "$bundle/vectors/"
for case_dir in empty bus_one bus; do
    mkdir "$bundle/vectors/$case_dir"
    cp "$vectors/$case_dir"/{prototypes.f32,coefficients.f32,boxes.f32,masks.u8} "$bundle/vectors/$case_dir/"
done
(cd "$bundle" && find driver firmware vectors README.md -type f | LC_ALL=C sort | xargs sha256sum > SHA256SUMS)
tar -czf kr260-arm-smoke.tar.gz -C "$stage" kr260-arm-smoke
```

## Run on KR260

These commands assume an AMD Kria Linux image with `xmutil`, a running DFX manager, the AMD `xlnx,afi-fpga` driver, `dtc` and `fdtoverlay`, Python, and matching kernel headers. Compile the module for the exact running kernel and follow the board's module signing policy. Use the serial console or an independent PS network connection if the current PL app provides networking. Get the board owner's approval before replacing an active PL app.

Copy the bundle to the board and extract it as `~/kr260-arm-smoke`. This preflight checks the running kernel build path and resolves the overlay against the actual base device tree without loading it.

```bash
tar -xzf ~/kr260-arm-smoke.tar.gz -C ~
cd ~/kr260-arm-smoke
sha256sum -c SHA256SUMS
printf '%s\n' "$(tr -d '\000' </proc/device-tree/model)"
uname -mr
test "$(uname -m)" = aarch64
test -f "/lib/modules/$(uname -r)/build/Makefile"
test -d /sys/class/fpga_manager
if test -r "/boot/config-$(uname -r)"; then
    grep -E '^CONFIG_FPGA_MGR_ZYNQ_AFI_FPGA=[ym]$' "/boot/config-$(uname -r)"
fi
command -v xmutil dtc fdtoverlay python3
sudo xmutil listapps
tmp_dir=$(mktemp -d)
sudo cp /sys/firmware/fdt "$tmp_dir/base.dtb"
sudo fdtoverlay -i "$tmp_dir/base.dtb" -o "$tmp_dir/merged.dtb" firmware/postprocess.dtbo
make -C driver module
python3 driver/board_smoke.py vectors --fixtures-only
```

Continue after every preflight command succeeds. On an image with different base-tree labels or a different loader, adapt the overlay to that image before accessing MMIO. The overlay expects `amba`, `fpga_full`, `zynqmp_clk` and `zynqmp_reset`. It sets PL0 to the 99.999001 MHz reported by the Vivado PS configuration. It configures the HP0 and FPD HPM AFI widths using the same hardware handoff.

```bash
sudo install -d /lib/firmware/xilinx/kr260-postprocess
sudo install -m 0644 firmware/{postprocess.bit.bin,postprocess.dtbo,shell.json} /lib/firmware/xilinx/kr260-postprocess/
# Run unloadapp only if listapps shows an active app that can be stopped.
# sudo xmutil unloadapp
sudo xmutil loadapp kr260-postprocess
sudo insmod driver/kr260_postprocess.ko
sudo test -c /dev/kr260_postprocess
set -o pipefail
sudo python3 driver/board_smoke.py vectors 2>&1 | tee kr260-smoke.log
```

If the device node is absent after loading, capture `sudo dmesg | tail -100` and `sudo cat /sys/kernel/debug/devices_deferred` if available. Verify the AFI driver, FPGA manager, and clock before trying MMIO. After all three cases pass and the smoke process has closed the device, use `sudo rmmod kr260_postprocess` before unloading the PL app. Board results should include `uname -mr`, the loaded app, and the three actual smoke outcomes.

## References

- [KR260 app loading](https://docs.amd.com/r/en-US/ug1092-kr260-starter-kit/Accelerated-Application-Package-Selection)
- [AMD KR260 reference overlay](https://github.com/Xilinx/kria-apps-firmware/blob/main/boards/kr260/bist/kr260-bist.dtsi)
- [AMD AFI and clock device-tree generation](https://github.com/Xilinx/system-device-tree-xlnx/blob/xlnx_rel_v2025.2/device_tree/data/device_tree.tcl)
- [Linux DMA API](https://docs.kernel.org/core-api/dma-api-howto.html)
