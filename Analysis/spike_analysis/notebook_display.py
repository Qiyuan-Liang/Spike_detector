"""Explicit rich figure output, including kernels using the Agg backend."""
from io import BytesIO


def display_figure(figure, *, close=True, dpi=130):
    from IPython.display import Image, display
    import matplotlib.pyplot as plt
    buffer = BytesIO()
    figure.savefig(buffer, format='png', dpi=dpi, bbox_inches='tight',
                   facecolor=figure.get_facecolor())
    display(Image(data=buffer.getvalue()))
    if close:
        plt.close(figure)


def update_plot_cells(source):
    """Used by notebook rebuild scripts, without replacing user-owned settings."""
    import re
    source = source.replace('create(SELECTED); plt.show()', 'display_figure(create(SELECTED))')
    source = source.replace('plot_spatial_overlay(SELECTED); plt.show()',
                            'display_figure(plot_spatial_overlay(SELECTED))')
    # Every standalone show follows the figure assignment/export in these notebooks.
    if 'plt.show()' in source:
        figures = re.findall(r'^\s*(\w+)\s*=\s*plot_\w+\(', source, re.M)
        for figure in figures:
            source = source.replace('plt.show()', f'display_figure({figure})', 1)
    return source
