"""Read the shared river without loading the model or blocking on inference."""
import modal

app = modal.App("gpt-river-reader")
state = modal.Volume.from_name("gpt-river-state").with_mount_options(read_only=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("Flask==3.1.2")
    .add_local_python_source("app")
)


@app.function(image=image, volumes={"/river-state": state}, cpu=0.125, memory=256,
              min_containers=0, max_containers=1, buffer_containers=0,
              scaledown_window=5, timeout=15)
@modal.wsgi_app()
def snapshot():
    from app import create_app

    return create_app("/river-state/river.json", read_only=True, reload_state=state.reload)
