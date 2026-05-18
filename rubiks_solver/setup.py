import os
import sys
import platform
from setuptools import setup, Extension
from setuptools.command.build_ext import build_ext


class get_pybind_include:
    """Helper class to determine the pybind11 include path at build time."""
    def __str__(self):
        import pybind11
        return pybind11.get_include()


class BuildExt(build_ext):
    """Custom build extension to handle C++17 and platform-specific flags."""
    
    c_opts = {
        'msvc': ['/EHsc', '/std:c++17', '/O2'],
        'unix': ['-std=c++17', '-O3', '-fvisibility=hidden'],
        'mingw32': ['-std=c++17', '-O3', '-fvisibility=hidden', '-DMS_WIN64'],
    }
    
    link_opts = {
        'msvc': [],
        'unix': [],
        'mingw32': ['-static-libgcc', '-static-libstdc++'],
    }

    def build_extensions(self):
        ct = self.compiler.compiler_type
        
        # MinGW uses 'mingw32' as compiler type
        if ct == 'mingw32':
            opts = self.c_opts.get('mingw32', [])
            link_opts = self.link_opts.get('mingw32', [])
            opts.append('-DVERSION_INFO="%s"' % self.distribution.get_version())
        elif ct == 'unix':
            opts = self.c_opts.get('unix', [])
            link_opts = self.link_opts.get('unix', [])
            opts.append('-DVERSION_INFO="%s"' % self.distribution.get_version())
            if sys.platform == 'darwin':
                opts += ['-stdlib=libc++', '-mmacosx-version-min=10.14']
                link_opts += ['-stdlib=libc++', '-mmacosx-version-min=10.14']
        elif ct == 'msvc':
            opts = self.c_opts.get('msvc', [])
            link_opts = self.link_opts.get('msvc', [])
            opts.append('/DVERSION_INFO=\\"%s\\"' % self.distribution.get_version())
        else:
            # Fallback for unknown compilers
            opts = ['-std=c++17', '-O3']
            link_opts = []
        
        for ext in self.extensions:
            ext.extra_compile_args = opts
            ext.extra_link_args = link_opts
        
        build_ext.build_extensions(self)


# Force MinGW on Windows if MSVC is not available
if sys.platform == 'win32':
    # Check if we should use MinGW
    use_mingw = os.environ.get('USE_MINGW', '').lower() in ('1', 'true', 'yes')
    
    # Also check for distutils.cfg setting
    try:
        from distutils import ccompiler
        # This will be set if distutils.cfg specifies mingw32
    except:
        pass
    
    if use_mingw:
        # Monkey-patch to force MinGW
        import distutils.cygwinccompiler
        distutils.cygwinccompiler.get_msvcr = lambda: []


ext_modules = [
    Extension(
        "cube_core",
        sources=["cpp/bindings.cpp", "cpp/cube.cpp"],
        include_dirs=[get_pybind_include()],
        language='c++',
    ),
]

setup(
    ext_modules=ext_modules,
    cmdclass={"build_ext": BuildExt},
)
