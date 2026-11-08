"""
Worker interface for running AI tools in isolated subprocesses.
"""

import os
import sys
import json
import tempfile
import subprocess
from pathlib import Path
import traceback

from ..utils.logging_setup import get_logger
from ..utils.translations import _

logger = get_logger("plugin.worker_interface")

DEFAULT_TIMEOUT_SECONDS = 300


class WorkerInterface:
    """Interface for running AI tools in isolated subprocesses."""
    
    @staticmethod
    def get_python_executable():
        """Get the Python executable path from environment or use default."""
        # First try environment variable
        python_exe = os.environ.get("GIMP_TOOLSET_PYTHON")
        if python_exe and os.path.exists(python_exe):
            return python_exe
        
        # Try to find venv Python in the project directory
        project_root = Path(__file__).parent.parent.parent.parent
        venv_python = project_root / "venv" / "Scripts" / "python.exe"  # Windows
        if not venv_python.exists():
            venv_python = project_root / "venv" / "bin" / "python"  # Linux/Mac
        
        if venv_python.exists():
            return str(venv_python)
        
        # Try common locations
        candidates = [
            os.path.join(os.path.dirname(sys.executable), "python"),
            sys.executable.replace("pythonw.exe", "python.exe"),
            "python",
            "python3",
        ]
        
        for candidate in candidates:
            try:
                subprocess.run([candidate, "--version"], 
                              capture_output=True, check=True, timeout=5)
                return candidate
            except:
                continue
        
        return None
    
    @staticmethod
    def run_tool_in_subprocess(tool_name, input_file, parameters, output_dir,
                               timeout=DEFAULT_TIMEOUT_SECONDS):
        """
        Run an AI tool in a separate Python process.
        
        Args:
            tool_name: Name of the tool (e.g., "text_select")
            input_file: Path to input image file
            parameters: Dictionary of tool parameters
            output_dir: Directory for output files
            timeout: Seconds before the worker is killed
            
        Returns:
            Dictionary mapping output types to file paths, or raises RuntimeError on failure
        """
        python_exe = WorkerInterface.get_python_executable()
        if not python_exe:
            raise RuntimeError(_("Could not find Python executable. Please set GIMP_TOOLSET_PYTHON environment variable or ensure venv is set up."))
        
        # Create a worker script in a temporary location
        worker_script = WorkerInterface._create_worker_script()
        
        # Prepare the arguments
        args = [
            python_exe,
            worker_script,
            "--tool", tool_name,
            "--input", input_file,
            "--output-dir", output_dir,
            "--parameters", json.dumps(parameters)
        ]
        
        logger.debug(_("Running subprocess: {0}").format(args))
        
        try:
            # Run the subprocess
            result = subprocess.run(
                args,
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=str(Path(__file__).parent.parent.parent.parent),
                env=WorkerInterface._worker_environment(),
            )
            
            logger.debug(_("Subprocess stdout: {0}").format(result.stdout[:500]))
            if result.stderr:
                logger.debug(_("Subprocess stderr: {0}").format(result.stderr[:500]))
            
            if result.returncode != 0:
                if result.stderr:
                    error_msg = _("Subprocess failed with code {0}: {1}").format(
                        result.returncode, result.stderr[:500]
                    )
                else:
                    error_msg = _("Subprocess failed with code {0}").format(result.returncode)
                error_output = None
                if result.stdout:
                    # Try to parse error from JSON output
                    try:
                        error_output = json.loads(result.stdout.strip())
                        if not error_output.get("success"):
                            error_msg = error_output.get("error", error_msg)
                    except:
                        pass
                # A worker that reported success and then crashed while exiting
                # (e.g. native CUDA libraries tearing down) still produced its outputs.
                if not (isinstance(error_output, dict) and error_output.get("success")):
                    raise RuntimeError(error_msg)
                logger.warning(_("Worker reported success but exited with code {0}; using its outputs").format(result.returncode))
            
            # Parse the output
            output = json.loads(result.stdout.strip())
            if not output.get("success"):
                raise RuntimeError(output.get("error", _("Unknown error")))
            
            # Get output files dictionary
            output_files = output.get("outputs", {})
            
            # Verify files exist (output_files is a dict mapping types to paths)
            for file_type, file_path in output_files.items():
                if isinstance(file_path, str):
                    # It's a file path - check if it exists
                    if not os.path.exists(file_path):
                        logger.warning(_("Output file not found: {0} (type: {1})").format(file_path, file_type))
                elif isinstance(file_path, list):
                    # It's a list (e.g., polygons) - skip file existence check
                    logger.debug(_("Output '{0}' is a list with {1} items").format(file_type, len(file_path)))
                else:
                    logger.debug(_("Output '{0}' is {1} (not a file path)").format(file_type, type(file_path)))
            
            return output_files
            
        except subprocess.TimeoutExpired:
            raise RuntimeError(_("Tool '{0}' timed out after {1:g} seconds").format(tool_name, timeout))
        except json.JSONDecodeError as e:
            logger.error(_("Failed to parse subprocess output: {0}").format(e))
            logger.error(_("stdout: {0}").format(result.stdout[:500] if 'result' in locals() else 'N/A'))
            raise RuntimeError(_("Failed to parse tool output: {0}").format(e))
        except Exception as e:
            logger.error(_("Subprocess error: {0}").format(e), exc_info=True)
            raise RuntimeError(_("Failed to run tool '{0}': {1}").format(tool_name, e))
        finally:
            # Clean up worker script
            try:
                os.remove(worker_script)
            except:
                pass
    
    @staticmethod
    def _worker_environment():
        """
        Environment for the worker: src/ first on PYTHONPATH, so its imports
        don't depend on how the package was installed, and worker mode set,
        so the package skips its GIMP imports.
        """
        src_dir = str(Path(__file__).resolve().parents[2])
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [src_dir, env.get("PYTHONPATH")]))
        env["GIMP_TOOLSET_WORKER_MODE"] = "1"
        return env

    @staticmethod
    def _create_worker_script():
        """Create a temporary worker script."""
        # src/ on PYTHONPATH and worker mode come from _worker_environment().
        script_content = '''import sys
import json
import traceback

from thm_gimp_toolset.utils.logging_setup import get_logger
logger = get_logger("plugin.worker_script")

def main():
    # stdout carries only the final JSON result; anything else written to
    # stdout during the run, including by libraries, goes to stderr.
    result_stream = sys.stdout
    sys.stdout = sys.stderr
    try:
        import argparse
        parser = argparse.ArgumentParser()
        parser.add_argument("--tool", required=True)
        parser.add_argument("--input", required=True)
        parser.add_argument("--output-dir", required=True)
        parser.add_argument("--parameters", required=True)
        args = parser.parse_args()
        
        # Parse parameters
        parameters = json.loads(args.parameters)
        
        # Import and run the specific tool worker function
        # These are pure Python functions in tools/ that don't require GIMP
        if args.tool == "text_select":
            from thm_gimp_toolset.tools.text_select_worker import text_select_process
            outputs = text_select_process(args.input, parameters, args.output_dir)
            
        elif args.tool == "background_remove":
            from thm_gimp_toolset.tools.background_remove_worker import background_remove_process
            outputs = background_remove_process(args.input, parameters, args.output_dir)
            
        elif args.tool == "super_resolution":
            from thm_gimp_toolset.tools.super_resolution_worker import super_resolution_process
            outputs = super_resolution_process(args.input, parameters, args.output_dir)
            
        else:
            raise ValueError(f"Unknown tool: {args.tool}")
        
        # Return success
        result = {
            "success": True,
            "outputs": outputs
        }
        # Flushed now: if the process crashes while exiting, an unflushed
        # buffer would be lost and the caller would see empty output.
        result_stream.write(json.dumps(result) + "\\n")
        result_stream.flush()
        
    except Exception as e:
        error_result = {
            "success": False,
            "error": str(e),
            "traceback": traceback.format_exc()
        }
        result_stream.write(json.dumps(error_result) + "\\n")
        result_stream.flush()
        sys.exit(1)

if __name__ == "__main__":
    main()
'''
        
        # Write to temporary file
        fd, script_path = tempfile.mkstemp(suffix='.py', text=True)
        os.close(fd)
        
        with open(script_path, 'w') as f:
            f.write(script_content)
        
        return script_path

