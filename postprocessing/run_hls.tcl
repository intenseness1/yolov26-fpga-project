# Vitis HLS 2023.1 (legacy Tcl flow).
set here [file dirname [file normalize [info script]]]
set stage cosim
if {[info exists ::env(HLS_STAGE)]} {set stage $::env(HLS_STAGE)}
if {$stage ni {csim synth cosim}} {error "HLS_STAGE must be csim, synth or cosim"}

set vectors [file join $here build vectors]
if {[info exists ::env(HLS_VECTORS)]} {set vectors [file normalize $::env(HLS_VECTORS)]}
set build [file join $here build hls]
if {[info exists ::env(HLS_BUILD_DIR)]} {set build [file normalize $::env(HLS_BUILD_DIR)]}

set test_case ""
if {[info exists ::env(HLS_CASE)]} {set test_case $::env(HLS_CASE)}
set manifest [open [file join $vectors manifest.tsv] r]
set found 0
set max_count 1
while {[gets $manifest line] >= 0} {
    if {[llength $line] != 2} {error "Invalid manifest row: $line"}
    lassign $line name count
    if {![string is integer -strict $count] || $count < 0 || $count > 300} {
        error "Invalid count in manifest: $line"
    }
    if {$test_case eq "" || $test_case eq $name} {
        set found 1
        set max_count [expr {max($max_count, $count)}]
    }
}
close $manifest
if {!$found} {error "Fixture selection is empty: $test_case"}

# AXI depth controls co-simulation transfers. The synthesizable functions
# accept up to 300 detections regardless of the test-vector selection.
set logits_depth [expr {$max_count * 6400}]
set gemm_ports [list prototypes 204800 coefficients [expr {$max_count * 32}] logits $logits_depth]
set resize_ports [list logits $logits_depth boxes_xyxy [expr {$max_count * 4}] masks [expr {$max_count * 102400}]]
set designs {
    {mask_proto_gemm mask_proto_gemm.cpp TEST_GEMM_BASELINE gemm_ports}
    {mask_proto_gemm_optimized mask_proto_gemm.cpp TEST_GEMM_OPTIMIZED gemm_ports}
    {mask_upsample_bin mask_upsample_bin.cpp TEST_UPSAMPLE_BASELINE resize_ports}
    {mask_upsample_bin_optimized mask_upsample_bin.cpp TEST_UPSAMPLE_OPTIMIZED resize_ports}
}
set top_names {}
foreach design $designs {lappend top_names [lindex $design 0]}
if {[info exists ::env(HLS_TOP)] && $::env(HLS_TOP) ni $top_names} {
    error "Unknown HLS_TOP: $::env(HLS_TOP)"
}

file mkdir $build
cd $build
foreach design $designs {
    lassign $design top source selector ports
    if {[info exists ::env(HLS_TOP)] && $top ne $::env(HLS_TOP)} {continue}
    open_project -reset $top
    set_top $top
    set flags "-std=c++14 -ffp-contract=off"
    add_files [file join $here $source] -cflags $flags
    add_files -tb [file join $here testbench.cpp] -cflags "$flags -D$selector"
    add_files -tb $vectors
    open_solution -reset solution -flow_target vivado
    set_part xck26-sfvc784-2LV-c
    create_clock -period 10 -name default
    config_compile -pipeline_loops 1000000
    foreach {port depth} [set $ports] {
        set_directive_interface -mode m_axi -offset slave -bundle mem_$port -depth $depth $top $port
        set_directive_interface -mode s_axilite -bundle control $top $port
    }
    foreach port {count return} {
        set_directive_interface -mode s_axilite -bundle control $top $port
    }
    set args [list [file tail $vectors] $max_count]
    if {$test_case ne ""} {lappend args $test_case}
    csim_design -argv $args
    if {$stage ne "csim"} {csynth_design}
    if {$stage eq "cosim"} {cosim_design -tool xsim -rtl verilog -argv $args}
    close_project
}
exit
