# YOLO26n-seg KR260 Live FPGA Demo Guide & Script

Everything you need to set up, record, narrate, troubleshoot, and submit the live **AMD Kria KR260** FPGA demonstration for the **+5% extra credit**.

---

## 1. Pre-Recording Setup Checklist (~5 Minutes)

Do these steps **before** you hit Record so the demo runs in one smooth, uninterrupted take.

### A. Physical Connections
1. **Ethernet:** Plug the Ethernet cable from your Mac's USB-Ethernet adapter (`AX88179A`) into the **bottom-right RJ45 port** on the KR260 (the port right next to the 4 USB-A ports — *not* the top RJ45).
2. **Power:** Plug in the 12V KR260 power supply. Wait **~45–60 seconds** for Ubuntu to finish booting.
3. **LED Check:** Confirm the green power LED is on, the fan is spinning, and **both Ethernet link LEDs** on the bottom-right RJ45 port are lit/blinking.

### B. Mac Network Settings (Verify Once)
Open **System Settings → Network → USB 10/100/1000 LAN (`AX88179A`) → Details → TCP/IP**:
- **Configure IPv4:** `Manually`
- **IP address:** `192.168.2.1`
- **Subnet mask:** `255.255.255.0`
- **Router:** *(leave blank)*
- **Configure IPv6:** `Automatically`

### C. Verify Connection & Stage the One-Command Demo Script
Run these in your Mac Terminal:

```bash
# 1. Confirm the KR260 is reachable (<1 ms ping)
ping -c 2 192.168.2.20

# 2. One-time upload of the one-command live demo script to the KR260
scp /Users/shankerram/Downloads/yolov26-fpga-project/kr260_deploy/run_live_demo.sh \
    ubuntu@192.168.2.20:~/yolo26_fpga/run_live_demo.sh

# 3. SSH into the KR260
ssh ubuntu@192.168.2.20
```

Once logged into `ubuntu@kria` over SSH, run these two prep commands **before** hitting Record:

```bash
chmod +x ~/yolo26_fpga/run_live_demo.sh
sudo -v   # caches your sudo password for 15 min so no password prompt interrupts the video
```

*(Optional: do one dry run of `~/yolo26_fpga/run_live_demo.sh` before recording so the FPGA bitstream is already loaded and you verify every line prints cleanly! Then run `clear` so the terminal starts clean.)*

### D. Arrange Your Mac Screen Before Hitting Record
- **Left half of screen:** Mac Terminal logged into `ubuntu@kria` (bump font size up with `Cmd +` so text is crisp and readable on video!).
- **Right half of screen (ready to switch to):**
  1. **Preview** with `kr260_deploy/results/bus_fpga_v2_final.jpg` open.
  2. **QuickTime Player** with `kr260_deploy/results/side_by_side_cpu_vs_fpga.mp4` paused at `0:00`.

Quick command on your Mac to open both files before recording:
```bash
open /Users/shankerram/Downloads/yolov26-fpga-project/kr260_deploy/results/bus_fpga_v2_final.jpg
open -a "QuickTime Player" /Users/shankerram/Downloads/yolov26-fpga-project/kr260_deploy/results/side_by_side_cpu_vs_fpga.mp4
```

---

## 2. Exact Commands to Run During the Recording

You only need **ONE command** in the KR260 SSH terminal:

```bash
~/yolo26_fpga/run_live_demo.sh
```

What this single script does automatically (~18–20 seconds total):
1. Prints `/proc/device-tree/model` (`ZynqMP KR260 revB`) and `uname -srm` (proves real KR260 ARM Linux hardware).
2. Auto-loads `kr260-yolo26` via `xmutil` + `kr260_yolo26.ko` if freshly booted, then prints `xmutil listapps`, live `PL0` (`166.67 MHz`) and `PL1` (`100.0 MHz`) clock rates, and `dmesg` driver online confirmation.
3. Runs **live single-frame instance segmentation** on `bus.jpg` across all 4 HLS IPs and prints the exact detected objects, confidence scores, bounding boxes, and mask pixel counts (`truck 0.397`, `person 0.388`, `person 0.351`).
4. Runs **live 100-frame sequential benchmark** (`~86.6 ms/frame`, `11.55 FPS`, `11.73×`).
5. Runs **live 100-frame 3-stage pipelined benchmark** (`~48.6 ms/frame`, `20.58 FPS`, `20.91×`).
6. Prints the final comparison table and post-route resource utilization summary.

*(Optional extra proof on camera: in a second Mac Terminal tab, run `scp ubuntu@192.168.2.20:~/yolo26_fpga/bus_fpga_live_demo.jpg /tmp/ && open /tmp/bus_fpga_live_demo.jpg` right after the script finishes to prove the segmented image was literally just generated live on the board!)*

---

## 3. Full Spoken Demo Script & Camera Cues (~2.5–3 Minutes)

Record with your phone (landscape orientation) or a screen recording + phone cutaway to the physical KR260 board.

---

### Scene 1 — Physical KR260 Board Proof (`0:00 – 0:25`)
**[CAMERA: Point directly at the physical AMD Kria KR260 board on your desk. Show the power LED, spinning fan, and trace the Ethernet cable from the bottom-right RJ45 port directly into your MacBook.]**

> "Hi everyone, this is our live FPGA hardware demonstration of our end-to-end **YOLO26n-seg** instance segmentation accelerator running on an actual **AMD Kria KR260** board.
>
> Here is the physical KR260 powered on, connected directly over gigabit Ethernet to my MacBook via SSH. All inference, preprocessing, and mask postprocessing runs natively on the Kria's Zynq UltraScale+ FPGA fabric — nothing is simulated or running on my laptop."

---

### Scene 2 — Bitstream, Clocks & All 4 HLS IPs (`0:25 – 0:55`)
**[CAMERA: Pan smoothly to your Mac screen showing the Terminal logged into `ubuntu@kria`. Type and run `~/yolo26_fpga/run_live_demo.sh`.]**

> "I'm now running our one-command live demo script directly on the KR260.
>
> First, you can see the board verification: `ZynqMP KR260 revB` running Ubuntu ARM64, with our custom FPGA overlay `kr260-yolo26` loaded in slot 0 via `xmutil`.
>
> You can also see the live hardware clocks read from Linux debugfs: **166.67 MHz** on `PL0` driving our main neural network accelerator `yolo26n_seg_top`, and **100 MHz** on `PL1` driving our three companion HLS IPs — `norm_quant_stream_optimized` for input quantization, and `mask_proto_gemm_optimized` plus `mask_upsample_bin_optimized` for segmentation mask generation — all controlled by our custom Linux kernel DMA driver `/dev/kr260_yolo26`."

---

### Scene 3 — Live Inference & 100-Frame Benchmarks (`0:55 – 1:40`)
**[CAMERA: Keep camera steady on the Terminal as Steps 2, 3, and 4 print live.]**

> "Next, it runs live single-frame W8A8 INT8 instance segmentation on `bus.jpg`. You can see the exact bit-exact detections matching our C++ golden reference: a `truck` at `0.397` confidence with `25,638` mask pixels, and two `person` detections at `0.388` and `0.351`.
>
> Now it's running 100 consecutive frames sequentially on the physical FPGA — finishing at **86.6 milliseconds per frame**, or **11.55 FPS**, which is an **11.7× speedup** over the KR260's ARM Cortex-A53 CPU baseline of **1,015.7 milliseconds per frame** (0.97 FPS).
>
> Finally, it runs 100 frames using our 3-stage overlapped pipeline — overlapping preprocessing, the neural network core, and mask postprocessing across our three independent FPGA engines with zero-copy `mmap` DMA — achieving **48.58 milliseconds per frame**, or **20.58 FPS**: a **20.9× end-to-end speedup** over the on-board ARM CPU."

---

### Scene 4 — Visual Segmentation Output & Side-by-Side Video (`1:40 – 2:25`)
**[CAMERA: Point to the right half of your Mac screen. First show `bus_fpga_v2_final.jpg` in Preview for ~5 seconds, then click Play on `side_by_side_cpu_vs_fpga.mp4` in QuickTime Player.]**

> "Here is the segmented `bus.jpg` output generated directly by the KR260 FPGA, showing clean bounding boxes and pixel-level segmentation masks on the truck and both people.
>
> And here is our real-time-paced **100-frame side-by-side comparison video** recorded directly from the KR260. On the left is the KR260 ARM Cortex-A53 CPU running FP32 PyTorch at **0.97 FPS**. On the right is our KR260 FPGA accelerator running all 4 HLS IPs in full INT8. Both sides advance strictly by their real measured timestamps — you can see the FPGA finish all 100 frames with live segmentation masks in **8.4 seconds** while the ARM CPU is still on frame 9."

---

### Scene 5 — Architecture & Resource Wrap-Up (`2:25 – 2:50`)
**[CAMERA: Point back to the summary table at the bottom of the Terminal (or briefly pan back to the KR260 board).]**

> "To wrap up, the complete 4-IP design fits comfortably on the Kria K26 FPGA at **63% LUTs**, **60% DSPs**, **59% URAM**, and **91% BRAM** using DSP48E2 double-MAC packing (512 MACs/cycle on 3×3 convolutions), on-chip URAM ping-ponging across all 224 ops, full-width AXI bursts, and a 9-row URAM strip buffer for layer 0.
>
> All source code, Vivado reports, benchmark JSONs, and demo videos are included in our GitHub repository on `main`. Thanks for watching!"

---

## 4. Troubleshooting Guide (Everything Learned on Hardware)

| Symptom | Cause | Exact Fix |
|---|---|---|
| `ping 192.168.2.20` returns `Request timeout` | Either KR260 is still booting (~45–60s), cable is in the top RJ45 port, or Mac IPv4 reset to DHCP | 1. Verify cable is in **bottom-right RJ45** (next to 4 USB ports) and both LEDs are lit.<br>2. Check Mac `en8` has `192.168.2.1` (`ifconfig \| grep 192.168.2.1`).<br>3. Wait 45s after power-on and retry `ping`. |
| Mac Network settings says **"Invalid IP Address"** | You left `0.0.0.0` in the IP box | Type `192.168.2.1` in **IP address** and `255.255.255.0` in **Subnet mask**, leave Router empty, click OK. |
| `ssh` hangs or says `ControlSocket already exists` | Stale SSH socket from an earlier session | Run `rm -f /tmp/kr260.sock` and connect directly with `ssh ubuntu@192.168.2.20`. |
| `xmutil loadapp kr260-yolo26` fails ("slot busy") | Default Kria app (`k26-starter-kits`) or previous overlay is still loaded | Run `sudo xmutil unloadapp` first, then `sudo xmutil loadapp kr260-yolo26`. |
| `insmod` says `File exists` | `kr260_yolo26.ko` is already loaded | That's fine — just run `sudo chmod 666 /dev/kr260_yolo26` and continue. |
| `dmesg: read kernel buffer failed: Operation not permitted` | Ubuntu 24.04 restricts `dmesg` to root | Always use `sudo dmesg`. (`run_live_demo.sh` already uses `sudo dmesg`.) |
| `KR260_YOLO_RUN_INFER failed: -110` (timeout) or `sudo reboot` hangs | A stuck AXI transaction quarantined the driver | Unplug and replug the KR260 12V power cable, wait ~50s, SSH back in, and run `~/yolo26_fpga/run_live_demo.sh` (it auto-reloads everything cleanly). |
| Firmware `.bit.bin` becomes 0 bytes after power loss | Missing `sync` after copying to `/lib/firmware/xilinx/kr260-yolo26/` | Always run `sync` after `sudo install`. Re-copy from `~/yolo26_fpga/firmware_v2_final/` (or `kr260_deploy/firmware_v2_final/` on Mac). |
| OpenCV `.mp4` won't play in Mac QuickTime | OpenCV writes `mp4v` codec instead of H.264 | Re-encode on Mac with `avconvert --preset Preset1280x720 --source in.mp4 --output out.mp4 --replace`. *(The committed `side_by_side_cpu_vs_fpga.mp4` is already H.264!)* |

---

## 5. Submission Checklist (+5% Extra Credit)

Include these in your final course submission:
- [ ] **Your recorded live KR260 demo video** (showing the physical KR260 board + live terminal run + visual outputs)
- [ ] **Side-by-side comparison video:** `kr260_deploy/results/side_by_side_cpu_vs_fpga.mp4` (H.264)
- [ ] **Verified FPGA segmentation output:** `kr260_deploy/results/bus_fpga_v2_final.jpg`
- [ ] **Verified benchmark stats:** `kr260_deploy/results/fpga_stats_v2_final.json` & `fpga_stats_v2_final_pipelined.json`
- [ ] **Vivado post-route hardware reports:** `kr260_deploy/reports_v2_final/{utilization.rpt, utilization_hier.rpt, timing.rpt}`
- [ ] **Full source code + bitstream:** GitHub `main` (`https://github.com/intenseness1/yolov26-fpga-project`)
