"""Microzone-local presentation formatting; no scientific settings or fits."""
from functools import wraps
import textwrap
import matplotlib.pyplot as plt

DEFAULT_FORMAT=dict(title_pt=20.,panel_title_pt=18.,label_pt=16.,tick_pt=13.,
    annotation_pt=13.,legend_pt=13.,legend_title_pt=15.,roi_pt=11.,matrix_tick_pt=11.,
    matrix_value_pt=10.,caption_pt=11.,node_area_pt2=260.,dpi=300)
_FORMAT=DEFAULT_FORMAT.copy()


def configure_plot_format(overrides=None):
    """Notebook-owned display overrides; cannot change clustering or statistics."""
    values=DEFAULT_FORMAT.copy()
    if overrides:
        unknown=set(overrides)-set(values)
        if unknown:raise ValueError('Unknown microzone presentation fields: '+str(sorted(unknown)))
        values.update(overrides)
    if any(not isinstance(v,(int,float)) or v<=0 for v in values.values()):
        raise ValueError('Presentation sizes must be positive numbers')
    _FORMAT.clear();_FORMAT.update(values)
    return values.copy()


def plot_format():return _FORMAT.copy()


def plot_format_from_notebook(path=None):
    import ast,json
    from pathlib import Path
    from .paths import ANALYSIS_DIR
    nb=json.loads(Path(path or ANALYSIS_DIR/'microzone.ipynb').read_text())
    for cell in nb['cells']:
        if cell['cell_type']!='code':continue
        for node in ast.parse(''.join(cell['source'])).body:
            if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name) and node.targets[0].id=='MICROZONE_PLOT_FORMAT':
                return ast.literal_eval(node.value)
    return DEFAULT_FORMAT.copy()


def _wrap(value,width):
    return '\n'.join(textwrap.fill(line,width=max(18,width),break_long_words=False,
        break_on_hyphens=False) if len(line)>width and '$' not in line else line
        for line in value.split('\n'))


def _axes(fig):
    seen=set()
    def walk(ax):
        if id(ax) in seen:return
        seen.add(id(ax));yield ax
        for child in ax.child_axes:yield from walk(child)
    for ax in fig.axes:yield from walk(ax)


def _spread_projection_labels(ax):
    """Offset crowded diagnostic labels only; never move any neuron marker."""
    import numpy as np
    from matplotlib.transforms import Bbox
    old=[t for t in ax.texts if t.get_gid()=='roi-label']
    if not old:return
    values=[(t.get_text(),getattr(t,'xy',t.get_position())) for t in old]
    points=ax.transData.transform(np.asarray([v[1] for v in values]))
    scale=ax.figure.dpi/72.;font=plot_format()['roi_pt']
    radius=np.sqrt(plot_format()['node_area_pt2'])/2*scale
    occupied=[];bounds=ax.get_window_extent();renderer=ax.figure.canvas.get_renderer()
    fontprop=old[0].get_fontproperties();fontprop.set_size(font)
    for t in old:t.remove()
    # Close neighbors first; deterministic offsets remain in physical points.
    distance=np.linalg.norm(points[:,None]-points[None,:],axis=2)
    np.fill_diagonal(distance,np.inf)
    for index in np.argsort(distance.min(axis=1),kind='stable'):
        label,xy=values[index];center=points[index]
        width,height,_=renderer.get_text_width_height_descent(label,fontprop,False)
        half=np.array([width/2+2*scale,max(height,font*scale)/2+1*scale])
        offsets=[(0.,0.)]+[(r*np.cos(a),r*np.sin(a)) for r in [14,20,28,38,50,65,85]
                          for a in np.linspace(0,2*np.pi,16,endpoint=False)]
        chosen=offsets[-1]
        for offset in offsets:
            p=center+np.asarray(offset)*scale;box=Bbox.from_extents(*(p-half),*(p+half))
            if not bounds.contains(*box.p0) or not bounds.contains(*box.p1):continue
            if any(box.overlaps(other) for other in occupied):continue
            other_points=np.delete(points,index,axis=0)
            near=np.maximum(np.abs(other_points-p)-half,0)
            if len(near) and np.any(np.linalg.norm(near,axis=1)<radius+scale):continue
            chosen=offset;break
        p=center+np.asarray(chosen)*scale;occupied.append(Bbox.from_extents(*(p-half),*(p+half)))
        kwargs={} if chosen==(0.,0.) else dict(arrowprops=dict(arrowstyle='-',color='.45',lw=.55,shrinkA=2,shrinkB=6))
        ax.annotate(label,xy,xytext=chosen,textcoords='offset points',ha='center',va='center',
                    fontsize=font,color='#111827',zorder=4,gid='roi-label',**kwargs)


def format_figure(fig):
    """Enlarge text by role and let constrained layout allocate adequate space."""
    cfg=plot_format()
    width,height=fig.get_size_inches()
    for ax in _axes(fig):
        matrix=any(c.__class__.__name__=='QuadMesh' for c in ax.collections)
        ax.title.set_fontsize(cfg['panel_title_pt'])
        ax.title.set_text(_wrap(ax.title.get_text(),44 if len(fig.axes)<=2 else 34))
        ax.xaxis.label.set_fontsize(cfg['label_pt']);ax.yaxis.label.set_fontsize(cfg['label_pt'])
        ax.xaxis.label.set_text(_wrap(ax.xaxis.label.get_text(),35))
        ax.yaxis.label.set_text(_wrap(ax.yaxis.label.get_text(),35))
        tick=cfg['matrix_tick_pt'] if matrix else cfg['tick_pt']
        ax.tick_params(axis='both',which='major',labelsize=tick,pad=4)
        ax.xaxis.offsetText.set_fontsize(tick);ax.yaxis.offsetText.set_fontsize(tick)
        for text in ax.texts:
            if text.get_gid()=='roi-label':size=cfg['roi_pt']
            elif matrix:size=cfg['matrix_value_pt']
            else:size=cfg['annotation_pt']
            text.set_fontsize(size)
        legend=ax.get_legend()
        if legend is not None:
            legend.get_title().set_fontsize(cfg['legend_title_pt'])
            for text in legend.get_texts():text.set_fontsize(cfg['legend_pt'])
    for text in fig.texts:
        if text is getattr(fig,'_suptitle',None):
            text.set_fontsize(cfg['title_pt'])
            text.set_text(_wrap(text.get_text(),max(54,int(width*8))))
        else:
            text.set_fontsize(cfg['caption_pt'])
            text.set_text(_wrap(text.get_text(),max(54,int(width*11))))
    engine=fig.get_layout_engine()
    if engine is not None and engine.__class__.__name__=='ConstrainedLayoutEngine':
        engine.set(w_pad=.11,h_pad=.10,wspace=.12,hspace=.12)
    projections=[ax for ax in _axes(fig) if ax.get_gid()=='diagnostic-projection']
    if projections:
        fig.canvas.draw()
        for ax in projections:_spread_projection_labels(ax)
    fig._microzone_plot_format=cfg
    return fig


def slide_plot(function):
    """Local rc context makes larger defaults available while plotting, too."""
    @wraps(function)
    def draw(*args,**kwargs):
        cfg=plot_format()
        with plt.rc_context({'axes.titlesize':cfg['panel_title_pt'],
            'axes.labelsize':cfg['label_pt'],'xtick.labelsize':cfg['tick_pt'],
            'ytick.labelsize':cfg['tick_pt'],'legend.fontsize':cfg['legend_pt'],
            'figure.titlesize':cfg['title_pt'],'svg.fonttype':'none'}):
            result=function(*args,**kwargs)
            if hasattr(result,'get_layout_engine'):return format_figure(result)
            return result
    return draw


def save_slide_figure(fig,folder,stem):
    """PNG and editable SVG at the same physical size; no raster post-cropping."""
    from pathlib import Path
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    paths=[]
    with plt.rc_context({'svg.fonttype':'none'}):
        for ext in ['png','svg']:
            path=folder/(stem+'.'+ext)
            fig.savefig(path,dpi=int(plot_format()['dpi']),bbox_inches='tight',pad_inches=.035,transparent=True)
            paths.append(path)
    return paths
