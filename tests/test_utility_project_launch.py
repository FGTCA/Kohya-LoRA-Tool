import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kohya_gui import App, _schedule_initial_project_action, _run_mainloop_and_destroy
import kohya_gui
import tempfile
from tests.bridge_fixture import ModernUIBridge


class FakeRoot:
    def __init__(self):
        self.timers = []
        self.idle_callbacks = []
        self.after = Mock(side_effect=self._after)
        self.after_idle = Mock(side_effect=self._after_idle)

    def _after(self, _delay, callback):
        self.timers.append(callback)
        return len(self.timers)

    def _after_idle(self, callback):
        self.idle_callbacks.append(callback)
        return len(self.idle_callbacks)

    def run_modal_nested_loop(self):
        # A Tk message box runs a nested event loop while the project loader is
        # still on the stack. Any independently scheduled timer can fire here.
        while self.timers:
            self.timers.pop(0)()

    def run_idle(self):
        while self.idle_callbacks:
            self.idle_callbacks.pop(0)()


class UtilityProjectLaunchTests(unittest.TestCase):
    def test_label_editor_skips_hidden_training_ui_and_model_detection(self):
        import tkinter as tk
        app = App.__new__(App)
        config = dict(mode='style',base_type='anima',params={'repeats':3},trigger='style_mix')
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(kohya_gui.core,'load_project',return_value=config), \
                patch.object(kohya_gui.core,'detect_gpu_info',side_effect=AssertionError('unneeded GPU probe')), \
                patch.object(App,'_build_ui',side_effect=AssertionError('unneeded full UI')), \
                patch.object(App,'_build_home',side_effect=AssertionError('unneeded project list')), \
                patch.object(kohya_gui,'LabelEditorWindow') as editor:
            def open_popup(master, host, params):
                self.assertEqual(params['repeats'],3)
                popup = tk.Toplevel(master)
                popup.after(20,popup.destroy)
                return type('Editor',(),{'win':popup})()
            editor.side_effect = open_popup
            try:
                app.__init__(initial_project='fixture',initial_action='label_editor',utility_only=True)
                app.root.after(2000,app.root.quit)
                _run_mainloop_and_destroy(app.root)
                editor.assert_called_once()
            finally:
                try: app.root.destroy()
                except tk.TclError: pass
                editor.reset_mock()
                app.__dict__.clear()
                # Release Tk variables on the creating thread before later worker tests.
                import gc
                gc.collect()

    def test_closed_process_is_replaced_and_visible_process_is_reused(self):
        bridge = ModernUIBridge(object())
        args = ('--action', 'tools', '--utility-only')
        old = Mock(pid=1234, poll=Mock(return_value=0))
        fresh = Mock(pid=2345, poll=Mock(return_value=None))
        bridge._classic_utilities[args] = old
        with patch('gui.utility_windows.allow_foreground'), \
                patch('gui.utility_windows.raise_process_window', return_value=True) as restore, \
                patch('gui.modern_host.subprocess.Popen', return_value=fresh) as spawn:
            self.assertIs(bridge._spawn_classic(*args), fresh)
            self.assertIs(bridge._spawn_classic(*args), fresh)
            spawn.assert_called_once()
            restore.assert_called_once_with(fresh.pid)

    def test_missing_existing_window_is_not_reported_as_open(self):
        bridge = ModernUIBridge(object())
        args = ('--action', 'tools', '--utility-only')
        bridge._classic_utilities[args] = Mock(pid=1234, poll=Mock(return_value=None))
        with patch('gui.utility_windows.allow_foreground'), \
                patch('gui.utility_windows.raise_process_window', return_value=False), \
                patch('gui.modern_host.subprocess.Popen') as spawn:
            with self.assertRaisesRegex(RuntimeError, '窗口'):
                bridge._spawn_classic(*args)
            spawn.assert_not_called()

    def test_project_action_waits_until_project_restore_modal_returns(self):
        root = FakeRoot()
        state = {"project_loaded": False}
        events = []

        def open_project():
            events.append("project restore started")
            root.run_modal_nested_loop()
            state["project_loaded"] = True
            events.append("project restore finished")

        def open_utility():
            events.append("utility opened with project=%s" % state["project_loaded"])

        _schedule_initial_project_action(
            root,
            open_project,
            open_utility,
            lambda: state["project_loaded"],
        )

        root.timers.pop(0)()
        self.assertEqual(events, ["project restore started", "project restore finished"])

        root.run_idle()
        self.assertEqual(events[-1], "utility opened with project=True")

    def test_failed_project_restore_does_not_open_project_scoped_utility(self):
        root = FakeRoot()
        events = []

        _schedule_initial_project_action(
            root,
            lambda: events.append("project restore failed"),
            lambda: events.append("utility opened"),
            lambda: False,
            on_skip=lambda: events.append("utility host closed"),
        )

        root.timers.pop(0)()
        root.run_idle()
        self.assertEqual(events, ["project restore failed", "utility host closed"])


if __name__ == "__main__":
    unittest.main()
