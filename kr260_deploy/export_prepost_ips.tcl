# Synthesize and export the 3 pre/post-processing HLS IPs for the integrated KR260 block design:
#   1. mask_proto_gemm
#   2. mask_upsample_bin_optimized
#   3. norm_quant_stream_optimized
#
# Run on Balboa (Vitis 2026.1):
#   vitis-run --mode hls --tcl export_prepost_ips.tcl

set src_dir [file normalize $::env(PREPOST_SRC_DIR)]
set out_dir [file normalize $::env(PREPOST_OUT_DIR)]
file mkdir $out_dir
cd $out_dir

proc build_ip {top source cflags buffers controls} {
    global src_dir
    open_project -reset $top
    set_top $top
    add_files [file join $src_dir $source] -cflags $cflags
    open_solution -reset solution -flow_target vivado
    set_part xck26-sfvc784-2LV-c
    create_clock -period 10 -name default
    config_compile -pipeline_loops 1000000
    foreach {port depth} $buffers {
        set_directive_interface -mode m_axi -offset slave -bundle mem_$port -depth $depth $top $port
        set_directive_interface -mode s_axilite -bundle control $top $port
    }
    foreach port [concat $controls return] {
        set_directive_interface -mode s_axilite -bundle control $top $port
    }
    csynth_design
    export_design -format ip_catalog -rtl verilog
    close_project
}

build_ip mask_proto_gemm_optimized mask_proto_gemm.cpp "-std=c++14 -ffp-contract=off" \
    {prototypes 204800 coefficients 9600 logits 1920000} {count}

build_ip mask_upsample_bin_optimized mask_upsample_bin.cpp "-std=c++14 -ffp-contract=off" \
    {logits 1920000 boxes_xyxy 1200 masks 30720000} {count}

build_ip norm_quant_stream_optimized norm_quant_stream.cpp "-std=c++14 -DYOLO_INPUT_SIZE=320" \
    {input 102400 r 102400 g 102400 b 102400} {gain_q24 zero_point}

puts "ALL_PREPOST_IPS_EXPORTED"
exit
