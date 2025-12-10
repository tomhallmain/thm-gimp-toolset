#!/usr/bin/env python
"""
THM GIMP Toolset Plugin Entry Point

This file serves as the entry point for GIMP to load the plugin.
It should be placed in GIMP's plug-ins directory.
"""

from thm_gimp_toolset.plugin.toolset_plugin import ToolsetPlugin

# GIMP will instantiate this plugin
plugin = ToolsetPlugin()

