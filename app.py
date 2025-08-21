from flask import Flask, render_template, request, jsonify
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser,PydanticOutputParser
from dotenv import load_dotenv
from langchain_core.runnables import RunnableBranch,RunnableLambda
from pydantic import BaseModel,Field
from typing import Literal
from langchain_core.messages import AIMessage,HumanMessage
import markdown

### loading API key
load_dotenv()

## Creating a model
llm = HuggingFaceEndpoint(
    repo_id="openai/gpt-oss-20b",
    task="conversational",
    temperature=0.7,
    max_new_tokens=300
)

model = ChatHuggingFace(llm=llm)


### now for the format instructions.
class feelings(BaseModel):
    feeling: Literal['pos','neg'] = Field(description="if the overall sentiment of the user input is positive, then assign ONLY 'pos' or ONLY 'neg'  for positive and negative respectively and capture it in JSON format as such: say if its negative, then u do {{'feeling':'neg'}} or if its positive, you make it {{'feeling':'pos'}}")


### Creating Parsers.
parser = StrOutputParser()

parser2 = PydanticOutputParser(pydantic_object=feelings)


### Creating Prompts
prompt1 = PromptTemplate(
    template = """
You are a strict sentiment classifier. 
Output must STRICTLY follow this format:

{format_instructions}

User input: {details} and given the chat history: {chat_history}
""",
    input_variables=['details','chat_history'],
    partial_variables={"format_instructions": parser2.get_format_instructions()}
)

classifier_chain = prompt1 | model | parser2


## prompt if the sentiment is negative
prompt2 = PromptTemplate(
    template = "write an appropriate response to this negative sentimented user input and reply to the user.\n user input: \n {details} \n chat history so far: {chat_history}\n throw in a motivational quote too to encourage the user with their problems",
    input_variables=['details']
)


## prompt if the sentiment is positive
prompt3 = PromptTemplate(
    template = "write an appropriate response to this positive sentimented user input and reply to the user input.\n user input: \n {details}\n chat history so far: {chat_history}\n throw in a motivational quote too to encourage the user with their problems",
    input_variables=['details','chat_history']
)

# Classifier chain outputs a Pydantic object
classifier_chain = prompt1 | model | parser2

# Converting Pydantic object into a plain dict cuz of errors
def unwrap(feelings_obj, inputs):
    return {
        "feeling": feelings_obj.feeling,
        "details": inputs["details"],
        "chat_history": inputs["chat_history"]
    }


branch_chain = RunnableBranch(
    (lambda x: x["feeling"] == "neg", prompt2 | model | parser),
    (lambda x: x["feeling"] == "pos", prompt3 | model | parser),
    lambda x: "no sentiment spotted"
)

#final chain
chain = (
    {"feelings_obj": classifier_chain, "details": lambda x: x["details"], "chat_history": lambda x: x["chat_history"]}
    | RunnableLambda(lambda x: unwrap(x["feelings_obj"], x))
    | branch_chain
)


### APP.
chat_history = []

app = Flask(__name__)

@app.route("/")
def home_page():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    data = request.json
    user_input = data.get("message", "")

    ## appending user's input into the history
    chat_history.append(HumanMessage(content = user_input))

    ## triggering the model's answer to the query and storing it [markup as of now]
    response = chain.invoke({"details": user_input, 'chat_history':chat_history})

    ## appending the chatbot's output into the history
    chat_history.append(AIMessage(content = response))

    ## helps in properly formatting the markup language to actual, visible code 
    formatted = markdown.markdown(response, extensions=['tables','fenced_code','nl2br'])

    ## returns the final output
    return jsonify({"reply":formatted})


if __name__ == "__main__":
    app.run(debug=True, port=8000)


