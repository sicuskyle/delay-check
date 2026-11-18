import asyncio
import itertools
from concurrent.futures import ThreadPoolExecutor
import sys
import shutil
import subprocess
import tempfile
import logging
from pathlib import Path


class ToolError(Exception):
    pass


class CommandError(Exception):
    pass


class AnalysisCancelled(Exception):
    """Raised when the caller's should_stop() asked a running analysis to end."""


# Independent probes (the content sweep, the frame-rate check) run this many
# at a time, each in its own thread: the MFCC and the correlation release
# the GIL for most of their time. Measured on 8 cores: 2.2x faster with 4,
# little more beyond; processes were slower (starting each costs more).
PROBE_WORKERS = 4


async def run_in_threads(func, items, should_stop=None, workers: int = PROBE_WORKERS) -> list:
    """[func(item) for item in items], `workers` at a time in threads, in
    the order of items. should_stop is polled before each item; once it
    returns True this ends with AnalysisCancelled. On a cancel or an error,
    items not started yet are dropped.
    """
    def job(item):
        if should_stop is not None and should_stop():
            raise AnalysisCancelled("Analysis cancelled")
        return func(item)

    loop = asyncio.get_running_loop()
    pool = ThreadPoolExecutor(workers)
    try:
        return list(await asyncio.gather(*(loop.run_in_executor(pool, job, i) for i in items)))
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


_console_output = True


def set_console_output(enabled: bool) -> None:
    """Turns the pipeline's progress output on or off. Front ends that
    report progress their own way (the GUI) turn it off.
    """
    global _console_output
    _console_output = enabled


def console_enabled() -> bool:
    # sys.stdout is None when launched without a console (pythonw, the
    # delay-check-gui entry point).
    return _console_output and sys.stdout is not None


def echo(*args, **kwargs) -> None:
    """print() for the pipeline's progress output; silent when it is off."""
    if console_enabled():
        print(*args, **kwargs)


def mk_temp(temp_name: str) -> Path:
    try:
        temp_dir = Path(tempfile.gettempdir()) / temp_name
        temp_dir.mkdir(exist_ok=True)
        logging.debug(f"Created temporary directory: {temp_dir}")
        return temp_dir
    except OSError as e:
        logging.error(f"Failed to create temporary directory {temp_name}: {e}")
        raise


def check_tool(tool_name: str) -> str:
    try:
        tool_path = shutil.which(tool_name)
        if not tool_path:
            error_msg = f"Required tool '{tool_name}' not found in system PATH"
            logging.error(error_msg)
            raise ToolError(error_msg)
        logging.debug(f"Found tool '{tool_name}' at: {tool_path}")
        return tool_path
    except ToolError:
        raise
    except Exception as e:
        logging.error(f"Error checking for tool '{tool_name}': {e}")
        raise ToolError(f"Failed to check for tool '{tool_name}': {e}")


def print_Title(title: str, char_len: int = 0, character: str = "="):
    if char_len == 0:
        char_len = len(title) + int((len(title) / 2))
    echo("\n" + character * char_len)
    echo(f"{title.upper()}".center(char_len))
    echo(character * char_len)


def print_subt(title: str, char_len: int = 0, character: str = "-", center=False):
    if char_len == 0:
        char_len = len(title) + int((len(title) / 2))
    echo("\n" + character * char_len)
    if center:
        echo(f"{title.upper()}".center(char_len))
    else:
        echo(title)
    echo(character * char_len)


async def load_spinner(sync_func, *args, message: str = "", **kwargs):
    if not console_enabled():
        return await asyncio.to_thread(sync_func, *args, **kwargs)

    done = asyncio.Event()

    async def spinner():
        try:
            for c in itertools.cycle("|/-\\"):
                if done.is_set():
                    break

                if message != "":
                    sys.stdout.write(f"\r{message}... {c} ")
                else:
                    sys.stdout.write(f"\r{c} ")
                sys.stdout.flush()
                await asyncio.sleep(0.1)

            if message != "":
                sys.stdout.write("\r" + " " * (len(message) + 10) + "\r")
                sys.stdout.write(f"\r{message}...\n")
            else:
                sys.stdout.write("\r")
            sys.stdout.flush()
        except Exception as e:
            logging.debug(f"Spinner error: {e}")

    spinner_task = asyncio.create_task(spinner())

    try:
        result = await asyncio.to_thread(sync_func, *args, **kwargs)
        return result
    except Exception as e:
        logging.error(f"Error in spinner task: {e}")
        raise
    finally:
        done.set()
        try:
            await spinner_task
        except asyncio.CancelledError:
            pass


# How often a running command checks should_stop.
_CANCEL_POLL_SEC = 0.2


def run_cmd(cmd: list, showlog=False, should_stop=None) -> subprocess.CompletedProcess[str]:
    """Runs cmd to completion. With should_stop (a callable returning bool),
    the process is killed and AnalysisCancelled raised as soon as it returns
    True.
    """
    try:
        kwargs = {
            "stdout": None if showlog else subprocess.PIPE,
            "stderr": None if showlog else subprocess.PIPE,
            "text": True,
            "encoding": "utf-8",
            "errors": "ignore"
        }
        if sys.platform == "win32" and not console_enabled():
            # Without a console of our own, Windows would open a new one
            # for each child process.
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW

        logging.debug(f"Executing command: {' '.join(cmd)}")
        with subprocess.Popen(cmd, **kwargs) as proc:
            try:
                while True:
                    try:
                        stdout, stderr = proc.communicate(
                            timeout=None if should_stop is None else _CANCEL_POLL_SEC
                        )
                        break
                    except subprocess.TimeoutExpired:
                        if should_stop():
                            raise AnalysisCancelled("Command cancelled")
            except BaseException:
                proc.kill()
                raise
        result = subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)

        if result.returncode != 0:
            error_msg = f"Command failed with exit code {result.returncode}"
            logging.error(error_msg)

            if not showlog:
                if result.stdout:
                    logging.error(f"Command stdout: {result.stdout}")
                if result.stderr:
                    logging.error(f"Command stderr: {result.stderr}")

            raise CommandError(error_msg)

        logging.debug("Command completed successfully")
        return result

    except (CommandError, AnalysisCancelled):
        raise
    except FileNotFoundError as e:
        error_msg = f"Command executable not found: {e}"
        logging.error(error_msg)
        raise CommandError(error_msg)
    except PermissionError as e:
        error_msg = f"Permission denied executing command: {e}"
        logging.error(error_msg)
        raise CommandError(error_msg)
    except Exception as e:
        error_msg = f"Unexpected error executing command: {e}"
        logging.error(error_msg)
        raise CommandError(error_msg)
