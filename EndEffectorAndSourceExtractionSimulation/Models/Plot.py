from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable, List, Optional, Union

if TYPE_CHECKING:
    from matplotlib.axes import Axes


@dataclass
class Series:
    """A single line within a :class:`Plot`."""
    label: str
    color: Optional[str] = None
    linestyle: str = "-"


@dataclass
class Plot:
    """
    Configuration and renderer for a single subplot inside a :class:`LivePlotter`.

    A subplot can contain multiple overlaid lines via ``extra_series``, which
    makes it easy to compare e.g. sensor data against simulated counterparts.

    Parameters
    ----------
    label:
        Primary line legend label and fallback subplot title.
    ylabel:
        Y-axis label.
    xlabel:
        X-axis label.
    color:
        Matplotlib colour string for the primary series.
        ``None`` lets Matplotlib choose automatically.
    linestyle:
        Matplotlib line style for the primary series (e.g. ``'-'``, ``'--'``,
        ``'-.'``, ``':'``).  Defaults to solid ``'-'``.
    title:
        Subplot title.  Either a plain string or a callable with the
        signature ``(x_data: list[float], y_data: list[float]) -> str``
        using the primary series data for dynamic titles.
        Defaults to ``label``.
    hline:
        Draw a dashed horizontal reference line at this y-value.
        Pass ``None`` to suppress the line entirely.  Default: ``0``.
    extra_series:
        Additional lines to overlay on the same subplot.
        Append data for these via ``LivePlotter.append(plot_index, x, y, series_index=N)``.
    """

    label: str
    ylabel: str = "Value"
    xlabel: str = "Time (s)"
    color: Optional[str] = None
    linestyle: str = "-"
    title: Union[str, Callable[[list, list], str], None] = None
    hline: Optional[float] = 0.0
    extra_series: List[Series] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.title is None:
            self.title = self.label

    @property
    def all_series(self) -> List[Series]:
        """Primary series followed by any extra_series, in order."""
        return [Series(self.label, self.color, self.linestyle)] + list(self.extra_series)

    def draw(self, ax: Axes, xs_per_series: List[list], ys_per_series: List[list]) -> None:
        """Render all series onto *ax*, clearing it first."""
        primary_xs = xs_per_series[0] if xs_per_series else []
        primary_ys = ys_per_series[0] if ys_per_series else []
        subplot_title = self.title(primary_xs, primary_ys) if callable(self.title) else self.title

        ax.clear()
        for series, xs, ys in zip(self.all_series, xs_per_series, ys_per_series):
            if xs:
                ax.plot(xs, ys, color=series.color, linestyle=series.linestyle, label=series.label)
        ax.set_ylabel(self.ylabel)
        ax.set_xlabel(self.xlabel)
        ax.set_title(subplot_title)
        ax.legend(loc='best')
        ax.grid(True)

        if self.hline is not None:
            ax.axhline(y=self.hline, color='k', linestyle='--', alpha=0.3)