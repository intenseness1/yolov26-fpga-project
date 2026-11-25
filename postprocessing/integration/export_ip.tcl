# Reopen an already synthesized Vivado-flow HLS solution.
open_project [file join $::env(VALIDATED_BUILD) $::env(HLS_TOP)]
open_solution solution
export_design -format ip_catalog -rtl verilog
close_project
exit
