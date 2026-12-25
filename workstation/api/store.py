from fastapi import APIRouter, HTTPException
from huggingface_hub.errors import EntryNotFoundError, GatedRepoError, RepositoryNotFoundError

from .. import secrets
from ..hub import store

router = APIRouter(prefix="/api/store")


def _ask(action):
    try:
        return action()
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err))
    except GatedRepoError:
        raise HTTPException(status_code=403, detail="Accept this model's terms on its Hugging Face page first.")
    except RepositoryNotFoundError:
        raise HTTPException(status_code=404, detail="This model was not found. It may be private or removed.")
    except Exception as err:
        raise HTTPException(status_code=502, detail=f"Could not reach Hugging Face: {err}")


@router.get("/models")
def models(category: str = "chat", search: str = "", sort: str = "downloads"):
    return _ask(lambda: store.search(category, search, sort))


@router.get("/model")
def model(repo_id: str):
    return _ask(lambda: store.details(repo_id))


@router.get("/access")
def access(repo_id: str):
    """What still stands between the user and a model that asks for permission."""
    return {"access": _ask(lambda: store.has_access(repo_id)), "token": secrets.token_status()}


@router.get("/readme")
def readme(repo_id: str):
    def read() -> dict:
        try:
            return {"text": store.readme(repo_id)}
        except EntryNotFoundError:
            return {"text": ""}

    return _ask(read)
