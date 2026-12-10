# Integrated KR260 Block Design for YOLO26n-seg (320x320 INT8)
# Wires:
#   - yolo26n_seg_top            @ 150 MHz (pl_clk0), HP0 (act+par) + HP1 (w256)
#   - mask_proto_gemm            @ 100 MHz (pl_clk1), HP2
#   - mask_upsample_bin_optimized @ 100 MHz (pl_clk1), HP2
#   - norm_quant_stream_optimized @ 100 MHz (pl_clk1), HP2 (when INCLUDE_PREPROC=1)

set yolo_ip_dir $::env(YOLO_IP_DIR)
set hanuman_dir $::env(HANUMAN_IP_DIR)
set include_preproc 1
if {[info exists ::env(INCLUDE_PREPROC)]} {set include_preproc $::env(INCLUDE_PREPROC)}

set proj_name [expr {$include_preproc ? "vivado_yolo26_full" : "vivado_yolo26_nopre"}]
create_project yolo26_kr260 [file join [pwd] $proj_name] -part xck26-sfvc784-2LV-c -force
set_property board_part xilinx.com:kr260_som:part0:2.0 [current_project]

set ip_repos [list \
    $yolo_ip_dir \
    [file join $hanuman_dir mask_proto_gemm solution impl ip] \
    [file join $hanuman_dir mask_upsample_bin_optimized solution impl ip]]
if {$include_preproc} {
    lappend ip_repos [file join $hanuman_dir norm_quant_stream_optimized solution impl ip]
}
set_property ip_repo_paths $ip_repos [current_project]
update_ip_catalog

create_bd_design yolo26_sys

# Zynq UltraScale+ PS with KR260 preset
create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e:3.5 ps
apply_bd_automation -rule xilinx.com:bd_rule:zynq_ultra_ps_e \
    -config {apply_board_preset "1"} [get_bd_cells ps]
set_property -dict [list \
    CONFIG.PSU__USE__M_AXI_GP0 {1} \
    CONFIG.PSU__USE__M_AXI_GP1 {0} \
    CONFIG.PSU__USE__S_AXI_GP2 {1} \
    CONFIG.PSU__USE__S_AXI_GP3 {1} \
    CONFIG.PSU__USE__S_AXI_GP4 {1} \
    CONFIG.PSU__FPGA_PL0_ENABLE {1} \
    CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ {150} \
    CONFIG.PSU__FPGA_PL1_ENABLE {1} \
    CONFIG.PSU__CRL_APB__PL1_REF_CTRL__FREQMHZ {100}] [get_bd_cells ps]

# Instantiate HLS accelerators
create_bd_cell -type ip -vlnv xilinx.com:hls:yolo26n_seg_top:1.0 yolo
create_bd_cell -type ip -vlnv xilinx.com:hls:mask_proto_gemm:1.0 gemm
create_bd_cell -type ip -vlnv xilinx.com:hls:mask_upsample_bin_optimized:1.0 upsample
if {$include_preproc} {
    create_bd_cell -type ip -vlnv xilinx.com:hls:norm_quant_stream_optimized:1.0 norm_quant
}

# SmartConnects: control (dual-clock), ddr_hp0 (150MHz), ddr_hp1 (150MHz), ddr_hp2 (100MHz)
set num_ctrl_mi [expr {$include_preproc ? 4 : 3}]
set num_hp2_si  [expr {$include_preproc ? 10 : 6}]

create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 control
set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI $num_ctrl_mi CONFIG.NUM_CLKS {2}] [get_bd_cells control]

create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 ddr_hp0
set_property -dict [list CONFIG.NUM_SI {2} CONFIG.NUM_MI {1}] [get_bd_cells ddr_hp0]

create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 ddr_hp1
set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {1}] [get_bd_cells ddr_hp1]

create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 ddr_hp2
set_property -dict [list CONFIG.NUM_SI $num_hp2_si CONFIG.NUM_MI {1}] [get_bd_cells ddr_hp2]

# Control AXI-Lite wiring
connect_bd_intf_net [get_bd_intf_pins ps/M_AXI_HPM0_FPD] [get_bd_intf_pins control/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins control/M00_AXI] [get_bd_intf_pins yolo/s_axi_control]
connect_bd_intf_net [get_bd_intf_pins control/M01_AXI] [get_bd_intf_pins gemm/s_axi_control]
connect_bd_intf_net [get_bd_intf_pins control/M02_AXI] [get_bd_intf_pins upsample/s_axi_control]
if {$include_preproc} {
    connect_bd_intf_net [get_bd_intf_pins control/M03_AXI] [get_bd_intf_pins norm_quant/s_axi_control]
}

# DDR HP0 (150 MHz): yolo activations + params
connect_bd_intf_net [get_bd_intf_pins yolo/m_axi_gmem_act] [get_bd_intf_pins ddr_hp0/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins yolo/m_axi_gmem_par] [get_bd_intf_pins ddr_hp0/S01_AXI]
connect_bd_intf_net [get_bd_intf_pins ddr_hp0/M00_AXI] [get_bd_intf_pins ps/S_AXI_HP0_FPD]

# DDR HP1 (150 MHz): yolo 256-bit weights
connect_bd_intf_net [get_bd_intf_pins yolo/m_axi_gmem_w256] [get_bd_intf_pins ddr_hp1/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins ddr_hp1/M00_AXI] [get_bd_intf_pins ps/S_AXI_HP1_FPD]

# DDR HP2 (100 MHz): Hanuman postprocessing (+ optional norm_quant)
set hp2_masters {
    gemm/m_axi_mem_prototypes
    gemm/m_axi_mem_coefficients
    gemm/m_axi_mem_logits
    upsample/m_axi_mem_logits
    upsample/m_axi_mem_boxes_xyxy
    upsample/m_axi_mem_masks
}
if {$include_preproc} {
    lappend hp2_masters \
        norm_quant/m_axi_mem_input \
        norm_quant/m_axi_mem_r \
        norm_quant/m_axi_mem_g \
        norm_quant/m_axi_mem_b
}
set idx 0
foreach master $hp2_masters {
    connect_bd_intf_net [get_bd_intf_pins $master] [get_bd_intf_pins [format "ddr_hp2/S%02d_AXI" $idx]]
    incr idx
}
connect_bd_intf_net [get_bd_intf_pins ddr_hp2/M00_AXI] [get_bd_intf_pins ps/S_AXI_HP2_FPD]

# Resets for 150 MHz (rst_150) and 100 MHz (rst_100)
create_bd_cell -type ip -vlnv xilinx.com:ip:xlconstant:1.1 locked
set_property CONFIG.CONST_VAL {1} [get_bd_cells locked]
create_bd_cell -type ip -vlnv xilinx.com:ip:xlconstant:1.1 unused_reset
set_property CONFIG.CONST_VAL {0} [get_bd_cells unused_reset]

foreach {rname clk_pin} {rst_150 ps/pl_clk0 rst_100 ps/pl_clk1} {
    create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:5.0 $rname
    set_property CONFIG.C_EXT_RESET_HIGH {0} [get_bd_cells $rname]
    connect_bd_net [get_bd_pins ps/pl_resetn0] [get_bd_pins $rname/ext_reset_in]
    connect_bd_net [get_bd_pins locked/dout] [get_bd_pins $rname/dcm_locked]
    connect_bd_net [get_bd_pins unused_reset/dout] [get_bd_pins [list $rname/aux_reset_in $rname/mb_debug_sys_rst]]
    connect_bd_net [get_bd_pins $clk_pin] [get_bd_pins $rname/slowest_sync_clk]
}

# Clock connections
connect_bd_net [get_bd_pins ps/pl_clk0] [get_bd_pins {
    ps/maxihpm0_fpd_aclk ps/saxihp0_fpd_aclk ps/saxihp1_fpd_aclk
    control/aclk ddr_hp0/aclk ddr_hp1/aclk yolo/ap_clk
}]

set clk100_pins {
    ps/saxihp2_fpd_aclk control/aclk1 ddr_hp2/aclk gemm/ap_clk upsample/ap_clk
}
if {$include_preproc} {lappend clk100_pins norm_quant/ap_clk}
connect_bd_net [get_bd_pins ps/pl_clk1] [get_bd_pins $clk100_pins]

# Reset connections
connect_bd_net [get_bd_pins rst_150/interconnect_aresetn] [get_bd_pins {control/aresetn ddr_hp0/aresetn ddr_hp1/aresetn}]
connect_bd_net [get_bd_pins rst_150/peripheral_aresetn] [get_bd_pins yolo/ap_rst_n]

connect_bd_net [get_bd_pins rst_100/interconnect_aresetn] [get_bd_pins ddr_hp2/aresetn]
set rst100_pins {gemm/ap_rst_n upsample/ap_rst_n}
if {$include_preproc} {lappend rst100_pins norm_quant/ap_rst_n}
connect_bd_net [get_bd_pins rst_100/peripheral_aresetn] [get_bd_pins $rst100_pins]

# AXI-Lite control address map
set ctrl_map {yolo 0xA0000000 gemm 0xA0010000 upsample 0xA0020000}
if {$include_preproc} {lappend ctrl_map norm_quant 0xA0030000}
foreach {ip offset} $ctrl_map {
    set seg [get_bd_addr_segs -of_objects [get_bd_intf_pins $ip/s_axi_control]]
    assign_bd_address -offset $offset -range 64K -target_address_space [get_bd_addr_spaces ps/Data] $seg
}

# Helper to map DDR LOW/HIGH and exclude QSPI/OCM on a given SAXIGP port
proc map_ddr_only {master saxigp hp_prefix} {
    set space [get_bd_addr_spaces -of_objects [get_bd_intf_pins $master]]
    foreach {suffix offset range} {
        DDR_LOW  0x0000000000000000 0x0000000080000000
        DDR_HIGH 0x0000000800000000 0x0000000800000000
    } {
        assign_bd_address -offset $offset -range $range -target_address_space $space \
            [get_bd_addr_segs "ps/${saxigp}/${hp_prefix}_${suffix}"]
    }
    foreach suffix {QSPI LPS_OCM} {
        exclude_bd_addr_seg -target_address_space $space \
            [get_bd_addr_segs "ps/${saxigp}/${hp_prefix}_${suffix}"]
    }
}

foreach master {yolo/m_axi_gmem_act yolo/m_axi_gmem_par} {
    map_ddr_only $master SAXIGP2 HP0
}
map_ddr_only yolo/m_axi_gmem_w256 SAXIGP3 HP1
foreach master $hp2_masters {
    map_ddr_only $master SAXIGP4 HP2
}

validate_bd_design
save_bd_design
puts "BOARD_DESIGN_VALIDATION_PASS (include_preproc=$include_preproc)"
puts "PL0_ACTUAL_MHZ: [get_property CONFIG.PSU__CRL_APB__PL0_REF_CTRL__ACT_FREQMHZ [get_bd_cells ps]]"
puts "PL1_ACTUAL_MHZ: [get_property CONFIG.PSU__CRL_APB__PL1_REF_CTRL__ACT_FREQMHZ [get_bd_cells ps]]"
