from fastapi import FastAPI
from pydantic import BaseModel


app = FastAPI()
users = []

class User(BaseModel):
    role: str
    name: str

@app.get("/health")
def health_check():
    return {"status" : "ok"}

@app.post("/add",status_code=201)
def add_post(user : User):
    role = user.role
    name = user.name
    users.append({"role": role, "name": name})
    return  {"id" : len(users), "role": role, "name": name}

@app.get("/get/{id}")
def get_user(id: int):
    if id < 0 or id >= len(users):
        return {"error": "User not found"}
    return users[id]

@app.get("/list")
def list_users():
    return users                
@app.delete("/delete/{id}")
def delete_user(id: int):
    if id < 0 or id >= len(users):
        return {"error": "User not found"}
    deleted_user = users.pop(id)
    return {"message": "User deleted", "user": deleted_user}





