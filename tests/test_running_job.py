"""An answer is written while a job still fills it: no error, whatever the moment."""
import threading

from openterminal.api import clean


def test_answer_while_a_job_adds_keys():
    live, stop = {"a": {}}, threading.Event()

    def fill():
        n = 0
        while not stop.is_set():
            live["a"][n % 5000] = n
            n += 1
            if n % 5000 == 0:
                live["a"] = {}
    t = threading.Thread(target=fill)
    t.start()
    try:
        for _ in range(300):
            assert set(clean(live)) == {"a"}
    finally:
        stop.set()
        t.join()
