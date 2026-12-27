# Vivado Out-of-Context (OOC) synthesis + implementation with targeted FF replication
# Usage: vivado -mode batch -source us_put/fpga/vivado_ooc_fanout_opt.tcl -tclargs <verilog_dir> <out_dir> <period_ns> [max_fanout] [cell_pattern]

set verilog_dir  [file normalize [expr {$argc >= 1 ? [lindex $argv 0] : "C:/PLIS/hls/relu64x64_rf64/prj_per_layer/myproject_prj/solution1/impl/verilog"}]]
set out_dir      [file normalize [expr {$argc >= 2 ? [lindex $argv 1] : "C:/PLIS/us_put/fpga/reports/relu64x64_rf64_opt"}]]
set period_ns    [expr {$argc >= 3 ? [lindex $argv 2] : 5.000}]
set max_fanout   [expr {$argc >= 4 ? [lindex $argv 3] : 32}]
set cell_pattern [expr {$argc >= 5 ? [lindex $argv 4] : "*ir_reg_1109_reg*"}]
set part         "xc7z020clg400-1"

file mkdir $out_dir
set orig_dir [pwd]

# Stage sources in a private folder so Vivado never modifies/deletes files in impl/verilog
set stage_dir [file join $out_dir "_src"]
file delete -force $stage_dir
file mkdir $stage_dir

foreach f [glob -nocomplain [file join $verilog_dir "*.v"]] {
    file copy -force $f $stage_dir
}
foreach f [glob -nocomplain [file join $verilog_dir "*.vh"]] {
    file copy -force $f $stage_dir
}

set dat_src [glob -nocomplain [file join $verilog_dir "*.dat"]]
if {[llength $dat_src] == 0} {
    set syn_verilog_dir [file normalize [file join $verilog_dir ".." ".." "syn" "verilog"]]
    set dat_src [glob -nocomplain [file join $syn_verilog_dir "*.dat"]]
    if {[llength $dat_src] > 0} {
        puts "INFO: *.dat missing in $verilog_dir; falling back to $syn_verilog_dir"
    }
}
if {[llength $dat_src] == 0} {
    error "No *.dat weight files found in $verilog_dir or syn/verilog! Aborting to avoid synthesizing empty ROMs."
}
foreach f $dat_src {
    file copy -force $f $stage_dir
}

cd $stage_dir
create_project -in_memory -part $part

foreach f [glob -nocomplain *.v] {
    read_verilog $f
}
foreach f [glob -nocomplain *.vh] {
    add_files -norecurse $f
}
set dat_files [glob -nocomplain *.dat]
foreach f $dat_files {
    add_files -norecurse $f
}
puts "Loaded [llength $dat_files] weight .dat files: $dat_files"

# Create OOC clock constraint
set xdc_file [file join $out_dir "ooc_clock.xdc"]
set fh [open $xdc_file w]
puts $fh "create_clock -period $period_ns -name ap_clk \[get_ports ap_clk\]"
close $fh
read_xdc $xdc_file

synth_design -top myproject -part $part -mode out_of_context

# Apply MAX_FANOUT to target mux-index registers before optimization/placement
set mux_regs [get_cells -hier -filter "NAME =~ $cell_pattern && IS_SEQUENTIAL"]
if {[llength $mux_regs] > 0} {
    puts "Setting MAX_FANOUT=$max_fanout on [llength $mux_regs] cells matching $cell_pattern"
    set_property MAX_FANOUT $max_fanout $mux_regs
} else {
    puts "WARNING: No sequential cells matched pattern $cell_pattern"
}

opt_design
place_design -directive Explore

# Explicitly force replication on high-fanout nets driven by the matched registers
if {[llength $mux_regs] > 0} {
    set hi_pins [get_pins -of_objects $mux_regs -filter {DIRECTION == OUT}]
    set hi_nets [get_nets -of_objects $hi_pins]
    if {[llength $hi_nets] > 0} {
        puts "Forcing replication on [llength $hi_nets] nets: $hi_nets"
        phys_opt_design -force_replication_on_nets $hi_nets
    }
}

phys_opt_design -directive AggressiveFanoutOpt
route_design -directive Explore

set wns_pre [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup]]
if {$wns_pre < 0} {
    puts "=== Post-route WNS=$wns_pre ns < 0, running post-route phys_opt_design ==="
    phys_opt_design -directive AggressiveExplore
}

report_timing_summary -max_paths 10 -routable_nets -file [file join $out_dir "timing_summary_routed.rpt"]
report_utilization -file [file join $out_dir "utilization_placed.rpt"]
report_power -file [file join $out_dir "power_routed.rpt"]

set wns [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup]]
set whs [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -hold]]
puts "=== OOC FANOUT OPT RESULT (period=${period_ns}ns, max_fanout=${max_fanout}) ==="
puts "WNS=$wns ns, WHS=$whs ns"
puts "Reports saved to: $out_dir"

cd $orig_dir
file delete -force $stage_dir
