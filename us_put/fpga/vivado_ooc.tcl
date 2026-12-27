# Vivado Out-of-Context (OOC) synthesis + implementation script for myproject
# Usage: vivado -mode batch -source us_put/fpga/vivado_ooc.tcl -tclargs <verilog_dir> <out_dir> <period_ns>

set verilog_dir [file normalize [expr {$argc >= 1 ? [lindex $argv 0] : "C:/PLIS/hls/prj_per_layer/myproject_prj/solution1/impl/verilog"}]]
set out_dir     [file normalize [expr {$argc >= 2 ? [lindex $argv 1] : "C:/PLIS/hls/prj_per_layer/vivado_ooc"}]]
set period_ns   [expr {$argc >= 3 ? [lindex $argv 2] : 5.000}]
set part        "xc7z020clg400-1"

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
foreach f [glob -nocomplain *.dat] {
    add_files -norecurse $f
}

# Create OOC clock constraint
set xdc_file [file join $out_dir "ooc_clock.xdc"]
set fh [open $xdc_file w]
puts $fh "create_clock -period $period_ns -name ap_clk \[get_ports ap_clk\]"
close $fh
read_xdc $xdc_file

synth_design -top myproject -part $part -mode out_of_context
opt_design
place_design
phys_opt_design
route_design

report_timing_summary -max_paths 10 -routable_nets -file [file join $out_dir "timing_summary_routed.rpt"]
report_utilization -file [file join $out_dir "utilization_placed.rpt"]
report_power -file [file join $out_dir "power_routed.rpt"]

set wns [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup]]
set whs [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -hold]]
puts "=== OOC RESULT (period=${period_ns}ns) ==="
puts "WNS=$wns ns, WHS=$whs ns"
puts "Reports saved to: $out_dir"

cd $orig_dir
