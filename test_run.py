import sys
sys.path.insert(0, '.')
from app.application import TypeBoardApp
app = TypeBoardApp()
print("Application created successfully")
app.destroy()
print("Application destroyed successfully")