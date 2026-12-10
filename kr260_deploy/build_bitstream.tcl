# Build integrated KR260 bitstream + reports (utilization, timing, DRC) + .xsa
# Run from an empty build dir with YOLO_IP_DIR and HANUMAN_IP_DIR set.

source [file join [file dirname [file normalize [info script]]] create_block_design.tcl]

set design [get_files */yolo26_sys.bd]
generate_target all $design
set wrapper [make_wrapper -files $design -top]
add_files -norecurse $wrapper
set_property top yolo26_sys_wrapper [current_fileset]
update_compile_order -fileset sources_1

set jobs 8
if {[info exists ::env(VIVADO_JOBS)]} {set jobs $::env(VIVADO_JOBS)}

# Use Performance_ExplorePostRoutePhysOpt for strong timing closure on dense K26
set_property strategy Performance_ExplorePostRoutePhysOpt [get_runs impl_1]

launch_runs impl_1 -to_step write_bitstream -jobs $jobs
wait_on_run impl_1
set impl [get_runs impl_1]
set status [get_property STATUS $impl]
puts "IMPLEMENTATION_STATUS: $status"
if {![string match "write_bitstream Complete*" $status]} {
    error "Vivado implementation failed. See [get_property DIRECTORY $impl]/runme.log"
}

open_run impl_1
set release [file join [pwd] release]
file mkdir $release
report_timing_summary -file [file join $release timing.rpt]
report_utilization -file [file join $release utilization.rpt]
report_utilization -hierarchical -hierarchical_depth 3 -file [file join $release utilization_hier.rpt]
report_drc -file [file join $release drc.rpt]

foreach {kind label} {max SETUP min HOLD} {
    set worst [get_timing_paths -quiet -delay_type $kind -max_paths 1]
    if {[llength $worst] == 1} {
        set slack [get_property SLACK $worst]
        puts "IMPLEMENTED_${label}_SLACK_NS: $slack"
    }
}

file copy -force [file join [get_property DIRECTORY $impl] yolo26_sys_wrapper.bit] \
    [file join $release yolo26_kr260.bit]
write_hw_platform -fixed -include_bit -force -file [file join $release yolo26_kr260.xsa]
puts "BITSTREAM_HANDOFF_READY: $release"
