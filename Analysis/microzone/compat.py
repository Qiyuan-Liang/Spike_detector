"""Narrow lazy redirects for saved pickles and pre-cleanup analysis imports.

There are no duplicate implementations or stub modules in spike_analysis.
Retain this bridge while historical result caches use the former module names.
"""
import importlib
import importlib.abc
import importlib.util
import sys

MODULES=('microzone','microzone_audit','microzone_autok','microzone_autok_bank',
    'microzone_baseline_comparison','microzone_behavior','microzone_explore',
    'microzone_movement','microzone_notebook_autok','microzone_notebook_baseline',
    'microzone_notebook_updates','microzone_notebook_v103','microzone_pooled',
    'microzone_puff','microzone_puff_comparison','microzone_regions','cs_parallel',
    'mz_refinement','notebook_config')


class _AliasLoader(importlib.abc.Loader):
    def __init__(self,target):self.target=target
    def create_module(self,spec):return importlib.import_module(self.target)
    def exec_module(self,module):pass


class _LegacyFinder(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname=='microzone_tools' or fullname.startswith('microzone_tools.'):
            destination='microzone.tools'+fullname[len('microzone_tools'):]
        elif fullname.startswith('spike_analysis.') and fullname.split('.',1)[1] in MODULES:
            destination='microzone.'+fullname.split('.',1)[1]
        else:return None
        found=importlib.util.find_spec(destination)
        if found is None:return None
        return importlib.util.spec_from_loader(fullname,_AliasLoader(destination),
            is_package=found.submodule_search_locations is not None)


def install_legacy_imports():
    if not any(getattr(f,'_microzone_legacy_bridge',False) for f in sys.meta_path):
        finder=_LegacyFinder();finder._microzone_legacy_bridge=True
        sys.meta_path.insert(0,finder)
