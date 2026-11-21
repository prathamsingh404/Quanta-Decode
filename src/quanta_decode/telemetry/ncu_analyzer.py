"""Read counters reported by Nsight Compute for a single profiled kernel launch."""
import csv
import io
import re


# Metric names and human-readable labels used by Nsight Compute.
METRICS = {
    "achieved_occupancy": ("Achieved Occupancy", "sm__warps_active.avg.pct_of_peak_sustained_active"),
    "sm_throughput": ("Compute (SM) Throughput", "sm__throughput.avg.pct_of_peak_sustained_elapsed"),
    "dram_throughput": ("DRAM Throughput", "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
                        "dram__throughput.avg.pct_of_peak_sustained_elapsed"),
    "stall_long_scoreboard": ("Stall Long Scoreboard", "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct"),
    "stall_mem_throttle": ("Stall Memory Throttle", "smsp__warp_issue_stalled_mem_throttle_per_warp_active.pct"),
    "stall_inst_fetch": ("Stall Instruction Fetch", "smsp__warp_issue_stalled_instruction_fetch_per_warp_active.pct"),
    "stall_math_pipe": ("Stall Math Pipe Throttle", "smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct"),
    "registers_per_thread": ("Registers Per Thread", "launch__registers_per_thread"),
}


class NCUTelemetryAnalyzer:
    def __init__(self, architecture=None):
        self.architecture = architecture

    def parse_ncu_text_report(self, report_text):
        metrics = {}
        aliases = {alias.casefold(): key for key, names in METRICS.items() for alias in names}
        header = None
        detail_columns = None
        for row in csv.reader(io.StringIO(report_text)):
            if not row:
                continue
            cells = [cell.strip() for cell in row]
            if "Metric Name" in cells and "Metric Value" in cells:
                detail_columns = cells.index("Metric Name"), cells.index("Metric Value")
                continue
            if any(cell.casefold() in aliases for cell in cells) and "ID" in cells:
                header = cells
                continue
            pairs = []
            if detail_columns and len(cells) > max(detail_columns):
                pairs = [(cells[detail_columns[0]], cells[detail_columns[1]])]
            elif header and len(cells) == len(header):
                pairs = zip(header, cells)
            for name, value in pairs:
                key = aliases.get(name.casefold())
                if key and re.fullmatch(r"\d[\d,]*(?:\.\d+)?%?", value):
                    metrics.setdefault(key, float(value.rstrip("%").replace(",", "")))
        for key, names in METRICS.items():
            if key in metrics:
                continue
            for name in names:
                match = re.search(re.escape(name) + r"\s*(?:[:=]|%|register/thread)?\s*(\d+(?:\.\d+)?)", report_text, re.I)
                if match:
                    metrics[key] = float(match.group(1))
                    break
        return metrics

    def generate_argon_advice(self, metrics):
        """Summarize available observations without inferring stall causes from percentages."""
        return [f"{names[0]} measured {metrics[key]:g}{' registers/thread' if key == 'registers_per_thread' else '%'}."
                for key, names in METRICS.items() if key in metrics]
