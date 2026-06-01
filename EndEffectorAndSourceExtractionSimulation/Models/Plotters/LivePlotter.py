from __future__ import annotations

from typing import List, Optional

import matplotlib.pyplot as plt

from Models.Plot import Plot
from Models.Plotters.OfflinePlotter import OfflinePlotter


class LivePlotter(OfflinePlotter):
    """
    A flexible live-plotting helper for real-time simulation data.

    Each subplot is configured by a :class:`~Models.Plot.Plot` object.
    Layout is controlled by specifying either ``rows`` or ``cols``; the
    other dimension is computed automatically from the number of plots.

    Example – 2-row layout::

        import numpy as np
        from Models.Plot import Plot
        from Models.Plotters.LivePlotter import LivePlotter

        plotter = LivePlotter(
            plots=[
                Plot('Joint6 Error', ylabel='Error (rad)', color='b',
                     title=lambda x, y: f'Max: {np.max(np.abs(y)):.4f} rad'),
                Plot('Position Error', ylabel='Error (m)', color='r'),
            ],
            rows=2,
            title='Live Simulation',
        )

        # inside loop:
        plotter.append(0, t, joint6_err)
        plotter.append(1, t, pos_err)
        plotter.render(step)

        # after loop:
        plotter.finalize()

    Example – 3-column layout::

        plotter = LivePlotter(plots=[...], cols=3)
    """

    def __init__(
        self,
        plots: List[Plot],
        *,
        rows: Optional[int] = None,
        cols: Optional[int] = None,
        title: str = "Live Simulation",
        figsize: Optional[tuple] = None,
        update_interval: int = 100,
    ):
        # ── Force interactive backend BEFORE super().__init__ creates the figure ──
        import matplotlib
        import matplotlib.pyplot as plt
        if matplotlib.get_backend().lower() != 'tkagg':
            plt.switch_backend('TkAgg')
        plt.ion()

        super().__init__(plots, rows=rows, cols=cols, title=title, figsize=figsize)
        self._update_interval = update_interval

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def render(self, step: int = 0) -> None:
        """
        Conditionally redraw all subplots.

        Redraws only when ``step % update_interval == 0``.
        Pass ``step=0`` to force an immediate redraw.
        """
        if step % self._update_interval != 0:
            return
        try:
            import matplotlib.pyplot as plt
            self._draw()
            self.fig.canvas.draw()
            self.fig.canvas.flush_events()
            plt.pause(0.001)
        except Exception:
            pass

    def finalize(self) -> None:
        import matplotlib.pyplot as plt
        plt.ioff()
        self._draw()
        plt.show(block=True)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _draw(self) -> None:
        super()._draw()
        plt.pause(0.001)