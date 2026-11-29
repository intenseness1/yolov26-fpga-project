# Legacy Vitis HLS Tcl flow, including the 2023.1 release listed in the UCI slides.
set here [file dirname [file normalize [info script]]]
set size 320
if {[info exists ::env(YOLO_INPUT_SIZE)]} {set size $::env(YOLO_INPUT_SIZE)}
if {$size ni {320 640}} {error "YOLO_INPUT_SIZE must be 320 or 640"}
set clock_ns 10
if {[info exists ::env(HLS_CLOCK_NS)]} {set clock_ns $::env(HLS_CLOCK_NS)}
if {![string is double -strict $clock_ns] || $clock_ns <= 0} {error "HLS_CLOCK_NS must be positive"}
set mode synth
if {[info exists ::env(HLS_STAGE)]} {set mode $::env(HLS_STAGE)}
if {$mode ni {csim synth cosim}} {error "HLS_STAGE must be csim, synth or cosim"}
set vectors [file join $here build vectors_$size]
if {[info exists ::env(HLS_VECTORS)]} {set vectors [file normalize $::env(HLS_VECTORS)]}
set build [file join $here build hls]
if {[info exists ::env(HLS_BUILD_DIR)]} {set build [file normalize $::env(HLS_BUILD_DIR)]}

set part xck26-sfvc784-2LV-c
set pixels [expr {$size * $size}]
set max_pixels [expr {1920 * 1920}]
set setups {
    {letterbox_resize letterbox_resize.cpp TEST_LETTERBOX resize}
    {letterbox_resize_optimized letterbox_resize.cpp TEST_LETTERBOX_OPTIMIZED resize}
    {norm_quant_stream norm_quant_stream.cpp TEST_QUANT quant}
    {norm_quant_stream_optimized norm_quant_stream.cpp TEST_QUANT_OPTIMIZED quant}
}
set tops {}
foreach setup $setups {lappend tops [lindex $setup 0]}
if {[info exists ::env(HLS_TOP)] && $::env(HLS_TOP) ni $tops} {error "Unknown HLS_TOP: $::env(HLS_TOP)"}

set project_dir [file join $build ${size}px_${clock_ns}ns]
file mkdir $project_dir
cd $project_dir
foreach setup $setups {
    lassign $setup top source selector stage
    if {[info exists ::env(HLS_TOP)] && $top ne $::env(HLS_TOP)} {continue}
    if {![file exists [file join $vectors $stage.txt]]} {error "Generate test vectors for $size before running HLS"}
    open_project -reset $top
    set_top $top
    set flags "-std=c++14 -DYOLO_INPUT_SIZE=$size"
    add_files [file join $here $source] -cflags $flags
    add_files -tb [file join $here testbench.cpp] -cflags "$flags -D$selector"
    add_files -tb $vectors
    open_solution -reset solution -flow_target vivado
    set_part $part
    create_clock -period $clock_ns -name default
    # Hold auto-pipelining constant. The optimized sources request their loops explicitly.
    config_compile -pipeline_loops 1000000

    if {$stage eq "resize"} {
        set buffers [list input $max_pixels output $pixels metadata 10]
        set controls {width height}
    } else {
        set buffers [list input $pixels r $pixels g $pixels b $pixels]
        set controls {gain_q24 zero_point}
    }
    foreach {port depth} $buffers {
        set_directive_interface -mode m_axi -offset slave -bundle mem_$port -depth $depth $top $port
        set_directive_interface -mode s_axilite -bundle control $top $port
    }
    foreach port [concat $controls return] {
        set_directive_interface -mode s_axilite -bundle control $top $port
    }
    set argv_path [file tail $vectors]
    csim_design -argv $argv_path
    if {$mode ne "csim"} {csynth_design}
    if {$mode eq "cosim"} {cosim_design -tool xsim -rtl verilog -argv $argv_path}
    close_project
}
exit
