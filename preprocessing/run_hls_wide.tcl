set here [file dirname [file normalize [info script]]]
set mode cosim
if {[info exists ::env(HLS_STAGE)]} {set mode $::env(HLS_STAGE)}
if {$mode ni {csim synth cosim}} {error "HLS_STAGE must be csim, synth or cosim"}
set top letterbox_resize_wide
set build [file join $here build]
file mkdir $build
cd $build
open_project -reset "wide_320_$mode"
set_top $top
set flags "-std=c++14 -DYOLO_WIDE_EXPERIMENT -DYOLO_VITIS_WIDE -DTEST_LETTERBOX_WIDE"
add_files [file join $here letterbox_resize.cpp] -cflags $flags
add_files -tb [file join $here testbench.cpp] -cflags $flags
add_files -tb [file join $here build vectors_320]
open_solution -reset solution -flow_target vivado
set_part xck26-sfvc784-2LV-c
create_clock -period 10 -name default
config_compile -pipeline_loops 1000000
foreach {port depth} {input 921600 output 102400 metadata 10} {
    set_directive_interface -mode m_axi -offset slave -bundle mem_$port -depth $depth $top $port
    set_directive_interface -mode s_axilite -bundle control $top $port
}
foreach port {width height return} {
    set_directive_interface -mode s_axilite -bundle control $top $port
}
csim_design -argv vectors_320
if {$mode ne "csim"} {csynth_design}
if {$mode eq "cosim"} {cosim_design -tool xsim -rtl verilog -argv vectors_320}
exit
