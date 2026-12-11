# Run from this directory with Vitis 2026.1.
open_component build_v2_final -flow_target vivado -reset
set_top yolo26n_seg_top
add_files yolo26n_seg_top.cpp -cflags "-std=c++17 -I.."
add_files ../conv_layer/conv_layer.cpp -cflags "-std=c++17 -I.."
add_files ../gemm_engine/gemm_engine.cpp -cflags "-std=c++17 -I.."
add_files ../sppf_block/sppf.cpp -cflags "-std=c++17 -I.."
add_files ../spatial_ops/spatial_ops.cpp -cflags "-std=c++17 -I.."
add_files -tb test_yolo26n_seg_top.cpp -cflags "-std=c++17 -I.."
set_part xck26-sfvc784-2LV-c
create_clock -period 5.5
csynth_design
cosim_design -rtl verilog
export_design -format ip_catalog
exit
