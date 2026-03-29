from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles

from api.llm import symptoms_to_vector
from api.inference import hierarchical_predict
from api.schemas import PredictResponse, PredictRequest

# App
app = FastAPI(title="Medical Decision Support System")

# Static + Templates
app.mount(
    "/static",
    StaticFiles(directory="api/static"),
    name="static"
)

templates = Jinja2Templates(directory="api/templates")

# Web UI
@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "result": None,
            "error": None,
            "symptoms_text": "",
        },
    )


@app.post("/", response_class=HTMLResponse)
def analyze(
    request: Request,
    symptoms_text: str = Form(...)
):
    try:
        vector = symptoms_to_vector(symptoms_text)
        result = hierarchical_predict(vector)

        return templates.TemplateResponse(
            "index.html",
            {
                "request": request,
                "result": result,
                "error": None,
                "symptoms_text": symptoms_text,
            },
        )

    except Exception as e:
        return templates.TemplateResponse(
            "index.html",
            {
                "request": request,
                "result": None,
                "error": str(e),
                "symptoms_text": symptoms_text,
            },
        )

# API
@app.post("/predict", response_model=PredictResponse)
def predict_api(req: PredictRequest):
    vector = symptoms_to_vector(req.symptoms_text)
    return hierarchical_predict(vector)
