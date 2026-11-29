# Run from an empty build directory with VALIDATED_BUILD set to the exported IP tree.
# The smoke-test driver is bound to baseline GEMM plus optimized upsample.
set ::env(GEMM_TOP) mask_proto_gemm
source [file join [file dirname [file normalize [info script]]] create_block_design.tcl]

set design [get_files */postprocess.bd]
generate_target all $design
set wrapper [make_wrapper -files $design -top]
add_files -norecurse $wrapper
set_property top postprocess_wrapper [current_fileset]
update_compile_order -fileset sources_1

set jobs 4
if {[info exists ::env(VIVADO_JOBS)]} {set jobs $::env(VIVADO_JOBS)}
launch_runs impl_1 -to_step write_bitstream -jobs $jobs
wait_on_run impl_1
set implementation [get_runs impl_1]
set status [get_property STATUS $implementation]
puts "IMPLEMENTATION_STATUS: $status"
if {![string match "write_bitstream Complete*" $status]} {
    error "Vivado implementation failed. See [get_property DIRECTORY $implementation]/runme.log"
}

open_run impl_1
get_clocks -quiet
set release [file join [pwd] release]
file mkdir $release
report_timing_summary -file [file join $release timing.rpt]
report_utilization -file [file join $release utilization.rpt]
report_drc -file [file join $release drc.rpt]
foreach {kind label} {max SETUP min HOLD} {
    set worst [get_timing_paths -quiet -delay_type $kind -max_paths 1]
    if {[llength $worst] != 1} {error "No constrained $label timing path"}
    set slack [get_property SLACK $worst]
    puts "IMPLEMENTED_${label}_SLACK_NS: $slack"
    if {$slack < 0} {error "$label timing failed. See $release/timing.rpt"}
}
file copy [file join [get_property DIRECTORY $implementation] postprocess_wrapper.bit] \
    [file join $release postprocess.bit]
write_hw_platform -fixed -include_bit -force -file [file join $release postprocess.xsa]
puts "BITSTREAM_HANDOFF_READY: $release"
