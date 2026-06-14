"""Gradio UI for the deal-hunting price-estimation engine.

Launches a browser app that:
  - Shows existing deals from memory on page load (no pipeline run on refresh)
  - Runs the full scan → price → notify pipeline every 5 minutes via a timer
  - Only one pipeline run can be active at a time (concurrent runs are skipped)
  - Streams live colored agent logs into a scrollable HTML panel
  - Renders a 3D t-SNE scatter plot of the product vector store
  - Lets you click any deal row to manually trigger a push notification
"""

import logging
import queue
import threading
import time

import gradio as gr
import plotly.graph_objects as go
from dotenv import load_dotenv

from pricer.deals.memory import DealHunter
from pricer.logging_setup import reformat

load_dotenv(override=True)


class QueueHandler(logging.Handler):
    def __init__(self, log_queue):
        super().__init__()
        self.log_queue = log_queue

    def emit(self, record):
        self.log_queue.put(self.format(record))


def setup_logging(log_queue):
    handler = QueueHandler(log_queue)
    handler.setFormatter(logging.Formatter("[%(asctime)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))
    logging.getLogger().addHandler(handler)
    logging.getLogger().setLevel(logging.INFO)


def html_for(log_data):
    output = "<br>".join(log_data[-18:])
    return f"""
    <div id="scrollContent" style="height:400px;overflow-y:auto;border:1px solid #ccc;background-color:#222229;padding:10px;">
    {output}
    </div>
    """


class App:
    def __init__(self):
        self.hunter = None
        self._run_lock = threading.Lock()  # prevents concurrent pipeline runs
        self._queue_handler = None         # reuse one handler to avoid accumulation
        self._first_run = True             # run pipeline on first page load only

    def get_hunter(self) -> DealHunter:
        if not self.hunter:
            self.hunter = DealHunter()
        return self.hunter

    def table_for(self, opps):
        return [
            [
                opp.deal.product_description,
                f"${opp.deal.price:.2f}",
                f"${opp.estimate:.2f}",
                f"${opp.discount:.2f}",
                opp.deal.url,
            ]
            for opp in opps
        ]

    def do_run(self):
        opportunities = self.get_hunter().run()
        return self.table_for(opportunities)

    def _attach_queue_handler(self, log_queue):
        """Replace the single queue handler so log lines go to this run's queue only."""
        root = logging.getLogger()
        if self._queue_handler:
            root.removeHandler(self._queue_handler)
        self._queue_handler = QueueHandler(log_queue)
        self._queue_handler.setFormatter(
            logging.Formatter("[%(asctime)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
        )
        root.addHandler(self._queue_handler)
        root.setLevel(logging.INFO)

    def run_with_logging(self, initial_log_data):
        if not self._run_lock.acquire(blocking=False):
            # Another run is already in progress — yield current state and return
            yield initial_log_data, html_for(initial_log_data), self.table_for(self.get_hunter().memory)
            return

        log_queue = queue.Queue()
        result_queue = queue.Queue()
        self._attach_queue_handler(log_queue)

        def worker():
            try:
                result_queue.put(self.do_run())
            finally:
                self._run_lock.release()

        threading.Thread(target=worker, daemon=True).start()

        initial_result = self.table_for(self.get_hunter().memory)
        final_result = None

        while True:
            try:
                message = log_queue.get_nowait()
                initial_log_data.append(reformat(message))
                yield initial_log_data, html_for(initial_log_data), final_result or initial_result
            except queue.Empty:
                try:
                    final_result = result_queue.get_nowait()
                    yield initial_log_data, html_for(initial_log_data), final_result
                except queue.Empty:
                    if final_result is not None:
                        break
                    time.sleep(0.1)

    def get_initial_plot(self):
        fig = go.Figure()
        fig.update_layout(title="Loading vector store...", height=400)
        return fig

    def get_plot(self):
        documents, vectors, colors = DealHunter.get_plot_data(max_datapoints=800)
        fig = go.Figure(
            data=[
                go.Scatter3d(
                    x=vectors[:, 0],
                    y=vectors[:, 1],
                    z=vectors[:, 2],
                    mode="markers",
                    marker=dict(size=2, color=colors, opacity=0.7),
                )
            ]
        )
        fig.update_layout(
            scene=dict(
                xaxis_title="x",
                yaxis_title="y",
                zaxis_title="z",
                aspectmode="manual",
                aspectratio=dict(x=2.2, y=2.2, z=1),
                camera=dict(eye=dict(x=1.6, y=1.6, z=0.8)),
            ),
            height=400,
            margin=dict(r=5, b=1, l=5, t=2),
        )
        return fig

    def do_select(self, selected_index: gr.SelectData):
        hunter = self.get_hunter()
        hunter.init_planner_as_needed()
        opportunity = hunter.memory[selected_index.index[0]]
        hunter.planner.notifier.alert(opportunity)

    def run(self):
        # Initialize before Gradio starts so ChromaDB client exists before
        # any concurrent ui.load handlers fire and race to create it.
        self.get_hunter()

        with gr.Blocks(title="Deal Hunter", fill_width=True) as ui:
            log_data = gr.State([])

            with gr.Row():
                gr.Markdown(
                    '<div style="text-align:center;font-size:24px"><strong>Deal Hunter</strong>'
                    " — Agentic price-estimation engine</div>"
                )
            with gr.Row():
                gr.Markdown(
                    '<div style="text-align:center;font-size:14px">'
                    "Fine-tuned Llama on Modal + RAG over a 20k-item vector store + deep residual net"
                    " — scanning for deals and sending push notifications.</div>"
                )
            with gr.Row():
                opportunities_dataframe = gr.Dataframe(
                    headers=["Deal", "Price", "Estimate", "Discount", "URL"],
                    wrap=True,
                    column_widths=[6, 1, 1, 1, 3],
                    row_count=10,
                    column_count=5,
                    max_height=400,
                )
            with gr.Row():
                with gr.Column(scale=1):
                    logs = gr.HTML()
                with gr.Column(scale=1):
                    plot = gr.Plot(value=self.get_initial_plot(), show_label=False)

            def load_existing(_log_data):
                if self._first_run:
                    self._first_run = False
                    yield from self.run_with_logging(_log_data)
                else:
                    yield _log_data, html_for(_log_data), self.table_for(self.get_hunter().memory)

            ui.load(load_existing, inputs=[log_data], outputs=[log_data, logs, opportunities_dataframe])
            ui.load(self.get_plot, inputs=[], outputs=[plot])

            timer = gr.Timer(value=300, active=True)
            timer.tick(
                self.run_with_logging,
                inputs=[log_data],
                outputs=[log_data, logs, opportunities_dataframe],
            )

            opportunities_dataframe.select(self.do_select)

        ui.launch(share=False, inbrowser=True)


if __name__ == "__main__":
    App().run()
