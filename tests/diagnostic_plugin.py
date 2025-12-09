#!/usr/bin/env python3
#!/usr/bin/env python3
"""
Minimal working plugin for GIMP 3.0
"""

import sys

# Redirect stderr to stdout - CRITICAL for GIMP IPC
sys.stderr = sys.stdout

try:
    import gi
    gi.require_version('Gimp', '3.0')
    gi.require_version('GObject', '2.0')
    from gi.repository import Gimp, GObject, GLib
except ImportError as e:
    print(f"FATAL: Cannot import GIMP modules: {e}")
    sys.exit(1)

class WorkingPlugin(Gimp.PlugIn):
    """A working minimal plugin for GIMP 3.0."""
    
    # Required metadata
    __gproperties__ = {
        "name": (str, "Plugin Name", "Test Plugin",
                 "Test Plugin", GObject.ParamFlags.READABLE),
    }
    
    # Required GIMP 3.0 methods
    def do_get_i18n_name(self):
        return "Test Plugin"
    
    def do_get_i18n_description(self):
        return "Minimal working plugin"
    
    def do_get_i18n_help(self):
        return "This plugin works in GIMP 3.0"
    
    def do_get_i18n_menu_label(self):
        return "Test Plugin"
    
    def do_get_i18n_icon(self):
        return None
    
    def do_query_procedures(self):
        return ["test-working"]
    
    def do_create_procedure(self, name):
        if name != "test-working":
            return None
        
        # GIMP 3.0 API
        procedure = Gimp.Procedure.new(
            plugin=self,
            name=name,
            proc_type=Gimp.PDBProcType.PLUGIN,
            raw_func=self.run_test,
            menu_label="Working Test...",
            menu_path="<Image>/Filters/Test/",
            documentation="A working test procedure",
            help_id=name,
            attribution=("Test Author", "", "1.0")
        )
        
        # Arguments (GIMP 3.0 style)
        procedure.add_argument_from_property(self, "run-mode")
        procedure.add_argument_from_property(self, "image")
        procedure.add_argument_from_property(self, "drawables")
        
        return procedure
    
    def run_test(self, procedure, run_mode, image, n_drawables, drawables, args, data):
        """The actual procedure implementation."""
        print("DEBUG: run_test called")
        
        if run_mode == Gimp.RunMode.INTERACTIVE:
            print("DEBUG: Running in interactive mode")
            # Show dialog or similar
            pass
        
        # Return success
        return procedure.new_return_values(
            Gimp.PDBStatusType.SUCCESS,
            GLib.Error()
        )

# Export the plugin
__gimp_plugin__ = WorkingPlugin