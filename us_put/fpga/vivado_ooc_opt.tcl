# Vivado Out-of-Context (OOC) synthesis + implementation script with fanout optimization
# Usage: vivado -mode batch -source us_put/fpga/vivado_ooc_opt.tcl -tclargs <verilog_dir> <out_dir> <period_ns> [fanout_limit]

set verilog_dir  [file normalize [expr {$argc >= 1 ? [lindex $argv 0] : "C:/PLIS/hls/relu64x64_rf32/prj_per_layer/myproject_prj/solution1/impl/verilog"}]]
set out_dir      [file normalize [expr {$argc >= 2 ? [lindex $argv 1] : "C:/PLIS/us_put/fpga/reports/relu64x64_rf32_opt"}]]
set period_ns    [expr {$argc >= 3 ? [lindex $argv 2] : 5.000}]
set fanout_limit [expr {$argc >= 4 ? [lindex $argv 3] : 100}]
set part         "xc7z020clg400-1"

file mkdir $out_dir
set orig_dir [pwd]
cd $verilog_dir

create_project -in_memory -part $part

foreach f [glob -nocomplain *.v] {
    read_verilog $f
}
foreach f [glob -nocomplain *.vh] {
    add_files -norecurse $f
}
set dat_files [glob -nocomplain *.dat]
if {[llength $dat_files] == 0} {
    error "No *.dat weight files found in $verilog_dir! Aborting to avoid synthesizing empty ROMs."
}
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

synth_design -top myproject -part $part -mode out_of_context -fanout_limit $fanout_limit
opt_design
place_design -directive ExtraNetDelay_high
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
puts "=== OOC OPT RESULT (period=${period_ns}ns, fanout_limit=${fanout_limit}) ==="
puts "WNS=$wns ns, WHS=$whs ns"
puts "Reports saved to: $out_dir"

cd $orig_dir
