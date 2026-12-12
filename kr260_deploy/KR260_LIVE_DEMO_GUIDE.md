# YOLO26n-seg KR260 Live FPGA Demo Guide & Script

Everything you need to set up, record, narrate, and troubleshoot your live **AMD Kria KR260** FPGA demo for the **+5% extra credit**.

---

## Plain-English Cheat Sheet (What Those Technical Terms Mean)

You don't need to memorize jargon — here's what the script is actually doing in plain English:
- **`xmutil` / `kr260-yolo26`:** The Kria's built-in tool that loads our compiled hardware design (bitstream) onto the FPGA chip.
- **`kr260_yolo26.ko`:** Our custom Linux driver that lets Python send images to the FPGA and read results back.
- **`PL0 (166.67 MHz)` & `PL1 (100 MHz)`:** The two hardware clocks running the FPGA — `166.67 MHz` runs the main neural network, `100 MHz` runs the image prep and mask-drawing blocks.
- **`dmesg`:** Linux's hardware log — printing that one line just proves our FPGA driver is live and talking to the physical chip.

---

## 1. Pre-Recording Setup (~3 Minutes)

### A. Physical Board Setup
1. **Ethernet:** Plug the Ethernet cable from your Mac's USB-Ethernet adapter into the **bottom-right RJ45 port** on the KR260 (next to the 4 USB ports). Confirm both link LEDs are lit.
2. **Power:** Plug in the 12V KR260 power supply and wait **~45–60 seconds** for Ubuntu to boot.
3. **Mac Network (verify once):** System Settings → Network → USB LAN (`AX88179A`) → TCP/IP → **IPv4: Manually**, IP `192.168.2.1`, Subnet `255.255.255.0`, Router blank, **IPv6: Automatically**.

### B. Connect in Terminal (Paste One Line at a Time)
```bash
ping -c 2 192.168.2.20
```
```bash
ssh ubuntu@192.168.2.20
```
Once inside `ubuntu@kria`, cache your password so it doesn't pop up during recording, then clear the screen:
```bash
sudo -v
clear
```

### C. Stack Your Mac Windows (So Closing Each One Reveals the Next!)
Open your visuals on your Mac first:
```bash
open -a "QuickTime Player" /Users/shankerram/Downloads/yolov26-fpga-project/kr260_deploy/results/side_by_side_cpu_vs_fpga.mp4
open /Users/shankerram/Downloads/yolov26-fpga-project/kr260_deploy/results/bus_fpga.jpg
```
Now arrange your screen like this:
- **Left half:** Terminal (logged into `ubuntu@kria`, enlarged font with `Cmd +`).
- **Right half (stacked front to back):**
  1. **Front:** Browser open to GitHub `kr260_deploy/run_live_demo.sh` (`https://github.com/intenseness1/yolov26-fpga-project/blob/main/kr260_deploy/run_live_demo.sh`)
  2. **Behind GitHub:** Preview showing `bus_fpga.jpg`
  3. **Behind Preview:** QuickTime Player with `side_by_side_cpu_vs_fpga.mp4` paused at `0:00`

---

## 2. Exact Command to Run During the Demo

Just **one command** in the KR260 Terminal:

```bash
~/yolo26_fpga/run_live_demo.sh
```

---

## 3. Full Spoken Script & Camera Cues (~2.5 Minutes)

### Scene 1 — High-Level GitHub & Code Walkthrough (`0:00 – 0:40`)
**[CAMERA: Point at your Mac screen showing the Terminal on the left and GitHub on the right. Start on the repo root or `kr260_deploy/run_live_demo.sh` — scroll briefly as you talk.]**

> "Hi everyone, this is our live FPGA demo of our end-to-end **YOLO26n-seg** instance segmentation accelerator running on an actual **AMD Kria KR260** board.
>
> Quickly walking through our GitHub repo at a high level:
> - **`yolov26_fpga_project/`** holds our HLS C++ hardware engines — `yolo26n_seg_top` is the main dispatcher that runs all 224 layers of the neural network on the FPGA using shared `conv3x3`, `conv1x1` GEMM, SPPF pooling, and depthwise spatial engines, plus our teammates' preprocessing (`norm_quant`) and mask postprocessing (`mask_proto_gemm` + `mask_upsample_bin`) blocks.
> - **`model_export/`** quantizes the pretrained PyTorch model to full W8A8 INT8 and packs the weights and 224-op schedule.
> - **`kr260_deploy/`** has the Vivado block design, our custom Linux DMA kernel driver (`kr260_yolo26.c`), the Python runner (`run_kr260_demo.py`), and this one-command demo script (`run_live_demo.sh`).
>
> When I run `run_live_demo.sh`, it's going to verify we're on the real Kria hardware with our FPGA bitstream loaded, run a live segmentation test on `bus.jpg`, and then run 100-frame sequential and 3-stage pipelined benchmarks against the board's ARM CPU."

---

### Scene 2 — Physical KR260 Board Proof (`0:25 – 0:50`)
**[CAMERA: Pan down to the physical KR260 board on your desk. Point to each cable as you mention it.]**

> "Before I run it, here's the physical Kria KR260 board right here on my desk.
>
> You can see it's powered on here with the power cable and fan running, here's the Ethernet port connected directly to my Mac so I can SSH in and send the script over to the board, and here's the USB connection to my Mac as well. Everything you're about to see runs live on this physical FPGA — nothing is running on my laptop."

---

### Scene 3 — Run the Command & Narrate Live Results (`0:50 – 1:40`)
**[CAMERA: Pan back to the Mac Terminal. Type and run `~/yolo26_fpga/run_live_demo.sh`.]**

> "Now I'll run that one command on the Kria board.
>
> First, it confirms the hardware: `ZynqMP KR260 revB` running ARM Linux, with our custom FPGA design `kr260-yolo26` loaded onto the chip, running at **166.67 MHz** for the main neural network and **100 MHz** for our preprocessing and mask postprocessing blocks.
>
> Next, it runs a live single-frame test on `bus.jpg` across all four of our FPGA hardware blocks — detecting the truck and both people with exact pixel-level mask counts matching our C++ reference.
>
> Now it's running 100 consecutive frames sequentially on the FPGA — averaging **86.5 milliseconds per frame**, or **11.6 FPS**, which is nearly **12× faster** than the Kria's ARM CPU baseline of **1,016 milliseconds per frame** (under 1 FPS).
>
> And now it runs 100 frames with our 3-stage pipeline, which overlaps image prep, the neural network, and mask generation at the same time — reaching **48.6 milliseconds per frame**, or **20.6 FPS**: a **20.9× speedup** over the ARM CPU."

---

### Scene 4 — Reveal `bus_fpga.jpg` & Play Side-by-Side Video (`1:40 – 2:20`)
**[CAMERA: Focus on the right half of your Mac screen.]**

1. **Close the GitHub tab (`Cmd + W`)** to reveal `bus_fpga.jpg` behind it:
> "Closing GitHub here, you can see the actual segmented `bus.jpg` output produced by the KR260 FPGA — clean bounding boxes and pixel-level segmentation masks on the truck and both people."

2. **Close Preview (`Cmd + W`)** to reveal QuickTime Player behind it, then **press Spacebar** to play `side_by_side_cpu_vs_fpga.mp4`:
> "And closing that, here's a real-time side-by-side comparison on a real continuous video recorded directly on the KR260. On the left is the KR260's ARM CPU running FP32 PyTorch at **0.98 FPS** (`~1,016 ms/frame`), and on the right is our KR260 FPGA accelerator running our 3-stage pipeline at **20.6 FPS** (`48.6 ms/frame` — **20.9× faster**). Both sides advance strictly at their real measured speeds — you can see the FPGA smoothly segmenting every frame and finishing the entire clip in under 5 seconds while the ARM CPU is only on frame 5."

---

### Scene 5 — Quick Wrap-Up (`2:20 – 2:40`)
**[CAMERA: Show the final summary table in the Terminal (or briefly pan back to the KR260 board).]**

> "To wrap up, the full 4-block accelerator fits cleanly on the Kria KR260 at **63% LUTs**, **60% DSPs**, **59% URAM**, and **91% BRAM**, delivering **20.6 FPS** and a **20.9× speedup** over the on-board ARM CPU with verified bit-exact results. All source code, Vivado reports, benchmark logs, and demo videos are in our GitHub repo on `main`. Thanks for watching!"

---

## 4. Troubleshooting (Everything We Learned)

| Problem | Cause | Quick Fix |
|---|---|---|
| `ping 192.168.2.20` times out | Board still booting (~50s), wrong RJ45 port, or Mac IPv4 reset | Check Ethernet is in **bottom-right RJ45** (next to 4 USB ports) with both LEDs lit; confirm Mac `en8` is `192.168.2.1`; wait 45s and retry. |
| Mac says **"Invalid IP Address"** | Left `0.0.0.0` in the IP box | Enter `192.168.2.1` and subnet `255.255.255.0`, leave Router blank. |
| `zsh: parse error` when pasting | Pasted `#` comment lines into `zsh` | Paste only the command line itself, without `#` lines. |
| `xmutil loadapp` says slot busy | Default Kria app is still loaded | Run `sudo xmutil unloadapp` then `sudo xmutil loadapp kr260-yolo26`. |
| `insmod` says `File exists` | Driver already loaded | Normal — just run `sudo chmod 666 /dev/kr260_yolo26`. |
| `dmesg: Operation not permitted` | Ubuntu requires root for `dmesg` | Use `sudo dmesg`. (`run_live_demo.sh` already does.) |
| Timeout `-110` or `sudo reboot` hangs | Stuck AXI bus quarantined driver | Unplug & replug KR260 power, wait ~50s, SSH back in, run `~/yolo26_fpga/run_live_demo.sh`. |
| Video won't play in QuickTime | OpenCV `mp4v` codec | Re-encode on Mac with `avconvert --preset Preset1280x720 --source in.mp4 --output out.mp4 --replace`. *(Committed video is already H.264.)* |

---

## 5. Final Submission Checklist (+5% Extra Credit)

- [ ] Your recorded live KR260 demo video
- [ ] `kr260_deploy/results/side_by_side_cpu_vs_fpga.mp4` (H.264)
- [ ] `kr260_deploy/results/bus_fpga.jpg`
- [ ] `kr260_deploy/results/fpga_stats.json` & `fpga_stats_pipelined.json`
- [ ] `kr260_deploy/reports_v2_final/{utilization.rpt, utilization_hier.rpt, timing.rpt}`
- [ ] GitHub repo `main`: `https://github.com/intenseness1/yolov26-fpga-project`
