set repo $::env(VALIDATED_BUILD)
set gemm_top mask_proto_gemm
if {[info exists ::env(GEMM_TOP)]} {set gemm_top $::env(GEMM_TOP)}
if {$gemm_top ni {mask_proto_gemm mask_proto_gemm_optimized}} {error "Invalid GEMM_TOP"}
create_project postprocess_project [file join [pwd] vivado_${gemm_top}] -part xck26-sfvc784-2LV-c
set_property board_part xilinx.com:kr260_som:part0:2.0 [current_project]
set_property ip_repo_paths [list [file join $repo $gemm_top solution impl ip] \
    [file join $repo mask_upsample_bin_optimized solution impl ip]] [current_project]
update_ip_catalog
create_bd_design postprocess
create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e:3.5 ps
apply_bd_automation -rule xilinx.com:bd_rule:zynq_ultra_ps_e \
    -config {apply_board_preset "1"} [get_bd_cells ps]
set_property -dict [list CONFIG.PSU__USE__M_AXI_GP0 {1} CONFIG.PSU__USE__M_AXI_GP1 {0} CONFIG.PSU__USE__S_AXI_GP2 {1} \
    CONFIG.PSU__FPGA_PL0_ENABLE {1} CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ {100}] [get_bd_cells ps]

create_bd_cell -type ip -vlnv xilinx.com:hls:${gemm_top}:1.0 gemm
create_bd_cell -type ip -vlnv xilinx.com:hls:mask_upsample_bin_optimized:1.0 upsample
create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 control
create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 ddr
set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {2}] [get_bd_cells control]
set_property -dict [list CONFIG.NUM_SI {6} CONFIG.NUM_MI {1}] [get_bd_cells ddr]
connect_bd_intf_net [get_bd_intf_pins ps/M_AXI_HPM0_FPD] [get_bd_intf_pins control/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins control/M00_AXI] [get_bd_intf_pins gemm/s_axi_control]
connect_bd_intf_net [get_bd_intf_pins control/M01_AXI] [get_bd_intf_pins upsample/s_axi_control]
connect_bd_intf_net [get_bd_intf_pins ddr/M00_AXI] [get_bd_intf_pins ps/S_AXI_HP0_FPD]

set masters {gemm/m_axi_mem_prototypes gemm/m_axi_mem_coefficients gemm/m_axi_mem_logits
             upsample/m_axi_mem_logits upsample/m_axi_mem_boxes_xyxy upsample/m_axi_mem_masks}
set index 0
foreach master $masters {
    connect_bd_intf_net [get_bd_intf_pins $master] [get_bd_intf_pins [format "ddr/S%02d_AXI" $index]]
    incr index
}
create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:5.0 reset
set_property CONFIG.C_EXT_RESET_HIGH {0} [get_bd_cells reset]
create_bd_cell -type ip -vlnv xilinx.com:ip:xlconstant:1.1 locked
set_property CONFIG.CONST_VAL {1} [get_bd_cells locked]
create_bd_cell -type ip -vlnv xilinx.com:ip:xlconstant:1.1 unused_reset
set_property CONFIG.CONST_VAL {0} [get_bd_cells unused_reset]
connect_bd_net [get_bd_pins ps/pl_resetn0] [get_bd_pins reset/ext_reset_in]
connect_bd_net [get_bd_pins locked/dout] [get_bd_pins reset/dcm_locked]
connect_bd_net [get_bd_pins unused_reset/dout] [get_bd_pins {reset/aux_reset_in reset/mb_debug_sys_rst}]
connect_bd_net [get_bd_pins ps/pl_clk0] [get_bd_pins {ps/maxihpm0_fpd_aclk ps/saxihp0_fpd_aclk control/aclk ddr/aclk gemm/ap_clk upsample/ap_clk reset/slowest_sync_clk}]
connect_bd_net [get_bd_pins reset/interconnect_aresetn] [get_bd_pins {control/aresetn ddr/aresetn}]
connect_bd_net [get_bd_pins reset/peripheral_aresetn] [get_bd_pins {gemm/ap_rst_n upsample/ap_rst_n}]

foreach {ip offset} {gemm 0xA0000000 upsample 0xA0010000} {
    set seg [get_bd_addr_segs -of_objects [get_bd_intf_pins $ip/s_axi_control]]
    assign_bd_address -offset $offset -range 64K -target_address_space [get_bd_addr_spaces ps/Data] $seg
}
# Map only DDR through HP0. Keep PS QSPI and OCM outside the HLS address spaces.
foreach master $masters {
    set space [get_bd_addr_spaces -of_objects [get_bd_intf_pins $master]]
    foreach {segment offset range} {
        HP0_DDR_LOW  0x0000000000000000 0x0000000080000000
        HP0_DDR_HIGH 0x0000000800000000 0x0000000800000000
    } {
        assign_bd_address -offset $offset -range $range -target_address_space $space             [get_bd_addr_segs ps/SAXIGP2/$segment]
    }
    foreach segment {HP0_QSPI HP0_LPS_OCM} {
        exclude_bd_addr_seg -target_address_space $space [get_bd_addr_segs ps/SAXIGP2/$segment]
    }
}
validate_bd_design
save_bd_design
write_bd_tcl -force [file join [pwd] validated_${gemm_top}.tcl]
puts "BOARD_DESIGN_VALIDATION_PASS"
foreach space [get_bd_addr_spaces] {
    foreach seg [get_bd_addr_segs -of_objects $space] {
        puts "ADDR ${space}: ${seg} [get_property OFFSET $seg] [get_property RANGE $seg]"
    }
}
