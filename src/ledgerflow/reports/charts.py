"""Render immutable financial chart data to in-memory images using Agg."""

from io import BytesIO
from textwrap import fill
from threading import Lock

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MaxNLocator

from ledgerflow.presentation import indian_value
from ledgerflow.reports.models import Chart


_LOCK = Lock()
NAVY = "#142842"
GREEN = "#26725D"
RED = "#A13C46"
COLORS = (NAVY, GREEN, "#557B9C")


def chart_image(chart: Chart) -> tuple[BytesIO, float]:
    """Keep Decimal values in the document contract and use floats only to plot positions."""
    with _LOCK:
        count = len(chart.labels)
        height = min(4, max(2.35, .75 + count * .32)) if chart.kind == "horizontal" else 2.55
        figure = Figure(figsize=(7, height), dpi=160, facecolor="white", layout="constrained")
        canvas = FigureCanvasAgg(figure)
        axis = figure.add_subplot()
        coordinates = list(range(count))
        spacing = .76 / len(chart.series)
        relative = (len(chart.series) - 1) / 2
        try:
            for index, series in enumerate(chart.series):
                values = tuple(map(float, series.values))
                shifted = [position + (index - relative) * spacing for position in coordinates]
                color = COLORS[index]
                colors = [RED if amount < 0 else color for amount in values] if len(chart.series) == 1 else color
                labels = [indian_value(value, chart.unit, chart.currency) for value in series.values]
                if chart.kind == "horizontal":
                    bars = axis.barh(shifted, values, height=spacing, color=colors, label=series.label)
                    if count <= 8 and len(chart.series) == 1:
                        axis.bar_label(bars, labels=labels, padding=3, fontsize=8, color=NAVY)
                        axis.margins(x=.28)
                elif chart.kind == "bars":
                    bars = axis.bar(shifted, values, width=spacing, color=colors, label=series.label)
                    if count * len(chart.series) <= 8:
                        axis.bar_label(bars, labels=labels, padding=3, fontsize=8, color=NAVY)
                        axis.margins(y=.22)
                elif chart.kind == "waterfall":
                    bottoms, running = [], 0.0
                    for position, value in enumerate(values):
                        bottoms.append(0 if position in {0, count - 1} else running)
                        running += value
                    axis.bar(coordinates, values, bottom=bottoms, color=[NAVY, *(["#7592AA"] * (count - 2)), GREEN])
                    for position, (value, bottom, label) in enumerate(zip(values, bottoms, labels, strict=True)):
                        axis.annotate(label, (position, bottom + value), xytext=(0, 5 if value >= 0 else -6),
                                      textcoords="offset points", ha="center", va="bottom" if value >= 0 else "top",
                                      fontsize=7, color=NAVY)
                    axis.margins(y=.22)
                else:
                    axis.plot(coordinates, values, color=color, linewidth=2, label=series.label,
                              marker="o" if count <= 14 else None, markersize=3)
                    if count <= 10 and len(chart.series) == 1:
                        for point in {0, count - 1, max(coordinates, key=values.__getitem__)}:
                            axis.annotate(labels[point], (point, values[point]), textcoords="offset points",
                                          xytext=(0, 7), ha="center", fontsize=8, color=NAVY)
                        axis.margins(y=.28, x=.10)
            horizontal = chart.kind == "horizontal"
            value_axis = axis.xaxis if horizontal else axis.yaxis
            category_axis = axis.yaxis if horizontal else axis.xaxis
            # Dates can span a year in cash projections. Keep the full series and thin the tick labels only.
            stride = max(1, (count - 1) // 6 + 1) if chart.kind == "line" else 1
            visible = sorted(set((*coordinates[::stride], count - 1)))
            labels = [fill(chart.labels[i], width=26 if horizontal else 15, max_lines=2, placeholder="…") for i in visible]
            category_axis.set_ticks(visible, labels)
            if horizontal:
                axis.invert_yaxis()
            elif count > 4:
                for tick in axis.get_xticklabels():
                    tick.set_rotation(32)
                    tick.set_ha("right")
            value_axis.set_major_locator(MaxNLocator(nbins=5, integer=chart.unit == "count"))
            value_axis.set_major_formatter(FuncFormatter(lambda value, _: indian_value(
                int(value) if abs(value) >= 10 else round(value, 2), chart.unit, None,
            ).removesuffix(".00")))
            measure = chart.currency if chart.unit == "money" else "Count" if chart.unit == "count" else "Percent"
            if horizontal:
                axis.set_xlabel(measure)
            else:
                axis.set_ylabel(measure)
            axis.grid(axis="x" if horizontal else "y", alpha=.19)
            axis.set_axisbelow(True)
            axis.spines[["right", "top"]].set_visible(False)
            axis.tick_params(labelsize=8, colors=NAVY)
            if len(chart.series) > 1:
                axis.legend(loc="lower right", bbox_to_anchor=(1, 1.02), ncols=len(chart.series),
                            frameon=False, fontsize=8, borderaxespad=0)
            stream = BytesIO()
            canvas.print_png(stream)
            stream.seek(0)
            return stream, height / 7
        finally:
            figure.clear()
