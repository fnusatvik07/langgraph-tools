from typing import TypedDict,Annotated
from langgraph.graph.message import add_messages    

class State(TypedDict):
    messages: Annotated[list,add_messages]


# ["Hi","How are you. How can I help","What is Capital of USA","Washington DC","What about India"]





