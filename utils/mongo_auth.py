from dotenv import load_dotenv
load_dotenv()

import pymongo
import bcrypt
import os

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
DB_NAME = "sentiment_app"
COLLECTION_NAME = "users"

client = pymongo.MongoClient(MONGO_URI)
db = client[DB_NAME]
users = db[COLLECTION_NAME]

def signup_user(username, password):
    if users.find_one({"username": username}):
        return False, "Username already exists."
    hashed = bcrypt.hashpw(password.encode(), bcrypt.gensalt())
    users.insert_one({"username": username, "password": hashed})
    return True, "Signup successful!"

def login_user(username, password):
    user = users.find_one({"username": username})
    if not user:
        return False, "User not found."
    if bcrypt.checkpw(password.encode(), user["password"]):
        return True, "Login successful!"
    else:
        return False, "Incorrect password." 