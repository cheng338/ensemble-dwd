"""Only worker-owned base learner fits enter the DWD reporting scope."""
from contextlib import contextmanager
from contextvars import ContextVar
from threading import current_thread, main_thread

from dwd.gen_kern_dwd import KernGDWD
from dwd.reporting import serial_reporting
from threadpoolctl import threadpool_limits

from ensemble_dwd import _parallel_base
from parallel_error_policy_support import data, model


def test_parallel_base_fits_scope_reporting_and_final_fit_uses_caller(monkeypatch):
    assert _parallel_base.serial_reporting is serial_reporting
    inside = ContextVar('inside_base_fit', default=False)
    stages = []

    @contextmanager
    def observe_scope():
        assert current_thread() is not main_thread()
        assert not inside.get()
        token = inside.set(True)
        try:
            with serial_reporting():
                yield
        finally:
            inside.reset(token)

    original = KernGDWD.fit

    def observe_fit(learner, *args, **kwargs):
        worker = current_thread() is not main_thread()
        assert inside.get() == worker
        stages.append('base' if worker else 'final')
        return original(learner, *args, **kwargs)

    monkeypatch.setattr(_parallel_base, 'serial_reporting', observe_scope)
    monkeypatch.setattr(KernGDWD, 'fit', observe_fit)
    with threadpool_limits(1):
        fitted = model().fit(*data())
    assert fitted.base_execution_['effective_jobs'] == 2
    assert stages == ['base', 'base', 'final']
