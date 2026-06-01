from __future__ import annotations

import math
from typing import List, Optional

import matplotlib.pyplot as plt

from Models.Plot import Plot


class OfflinePlotter:
    """
    A one-shot plotter: accumulate data with :py:meth:`append` / :py:meth:`append_many`,
    then call :py:meth:`plot` to render and display the figure once.

    Layout is controlled by specifying either ``rows`` or ``cols``; the other
    dimension is computed automatically from the number of plots.

    Example::

        plotter = OfflinePlotter(
            plots=[
                Plot('Joint6 Error', ylabel='Error (rad)', color='b'),
                Plot('Position Error', ylabel='Error (m)', color='r'),
            ],
            rows=2,
            title='Results',
        )

        for t, je, pe in data:
            plotter.append(0, t, je)
            plotter.append(1, t, pe)

        plotter.plot()
    """

    def __init__(
        self,
        plots: List[Plot],
        *,
        rows: Optional[int] = None,
        cols: Optional[int] = None,
        title: str = "Results",
        figsize: Optional[tuple] = None,
    ):
        """
        Parameters
        ----------
        plots:
            Ordered list of :class:`~Models.Plot.Plot` objects, one per subplot.
        rows:
            Pin the number of rows; columns are auto-calculated.
        cols:
            Pin the number of columns; rows are auto-calculated.
            Specify *at most one* of ``rows``/``cols``.
            If neither is given, a single-column layout is used.
        title:
            Figure super-title.
        figsize:
            Matplotlib figure size ``(width, height)``.
            Defaults to ``(5 * n_cols, 4 * n_rows)``.
        """
        if not plots:
            raise ValueError("At least one Plot is required.")
        if rows is not None and cols is not None:
            raise ValueError("Specify either `rows` or `cols`, not both.")

        n = len(plots)

        if rows is not None:
            n_rows = rows
            n_cols = math.ceil(n / n_rows)
        elif cols is not None:
            n_cols = cols
            n_rows = math.ceil(n / n_cols)
        else:
            n_cols = 1
            n_rows = n

        self._plots = plots

        # Per-subplot, per-series data buffers
        self._x_data: List[List[List[float]]] = [
            [[] for _ in plot.all_series] for plot in plots
        ]
        self._y_data: List[List[List[float]]] = [
            [[] for _ in plot.all_series] for plot in plots
        ]

        if figsize is None:
            figsize = (5 * n_cols, 4 * n_rows)

        self._fig, axes_2d = plt.subplots(n_rows, n_cols, figsize=figsize, squeeze=False)
        self._fig.suptitle(title)

        self._axes: List[plt.Axes] = []
        for i, ax in enumerate(axes_2d.flat):
            if i < n:
                self._axes.append(ax)
            else:
                ax.set_visible(False)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def append(self, plot_index: int, x: float, y: float, series_index: int = 0) -> None:
        """Append a ``(x, y)`` data point to subplot *plot_index*, series *series_index*."""
        self._x_data[plot_index][series_index].append(x)
        self._y_data[plot_index][series_index].append(y)

    def append_many(self, x: float, y_values: List[float]) -> None:
        """
        Append one x value with a y for every subplot's primary series (series 0), in order.

        Convenient when all subplots share the same x tick (e.g. simulation time).
        """
        for i, y in enumerate(y_values):
            self.append(i, x, y)

    def plot(self) -> None:
        """Draw all subplots and show the figure (blocking)."""
        self._draw()
        plt.show()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _draw(self) -> None:
        for i, (ax, plot) in enumerate(zip(self._axes, self._plots)):
            plot.draw(ax, self._x_data[i], self._y_data[i])
        self._fig.tight_layout()
