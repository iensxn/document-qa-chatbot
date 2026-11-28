from flask import Flask, render_template, session, request, jsonify, redirect, url_for
from flask_socketio import SocketIO, emit
from flask_session import Session
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.llms import LlamaCpp
from langchain.callbacks.base import BaseCallbackHandler
from langchain.callbacks.manager import CallbackManager
from langchain.prompts import PromptTemplate
import pymysql

app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins="*")
app.config["SESSION_PERMANENT"] = False
app.config["SESSION_TYPE"] = "filesystem"
Session(app)
# Database configuration
db_config = {
    'host': '127.0.0.1',
    'user': 'username',
    'password': 'password',
    'database': 'rag',
    'charset': 'utf8mb4',
}

def get_db_connection():
    return pymysql.connect(**db_config)

@app.route('/login', methods=['GET'])
def login_page():
    return render_template('login.html')

@app.route('/login', methods=['POST'])
def login():
    data = request.json
    username = data.get('username')
    password = data.get('password')

    with get_db_connection() as conn:
        with conn.cursor(pymysql.cursors.DictCursor) as cursor:
            cursor.execute("SELECT * FROM user WHERE username = %s", (username,))
            user = cursor.fetchone()

            if user and user['password'] == password:
                session['user_id'] = user['id']
                session['username'] = user['username']
                return jsonify({"success": True})
            
    return jsonify({"success": False, "message": "Invalid username or password"})

#--------------------------------------------------------------------------------

@app.route('/register', methods=['GET'])
def register_page():
    return render_template('register.html')

@app.route('/register', methods=['POST'])
def register():
    data = request.json
    username = data.get('username')
    password = data.get('password')

    if not username or not password:
        return jsonify({"success": False, "message": "Missing username or password"})

    try:
        with get_db_connection() as conn:
            with conn.cursor(pymysql.cursors.DictCursor) as cursor:
                sql = "INSERT INTO user (username, password) VALUES (%s, %s)"
                cursor.execute(sql, (username, password))
                cursor.execute("SELECT * FROM user WHERE username = %s", (username,))
                user = cursor.fetchone()
                session['user_id'] = user['id']
                session['username'] = user['username']
            conn.commit()
        return jsonify({"success": True})
    except Exception as e:
        return jsonify({"success": False, "message": str(e)})

@app.route('/logout', methods=['POST'])
def logout():
    session.clear()
    return redirect(url_for('login_page'))

# 保護路由的裝飾器
def login_required(f):
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            return redirect(url_for('login_page'))
        return f(*args, **kwargs)
    return decorated_function

#----------------------------------------------------------------------------


# 全局变量
qa_chain = None
chat_history = []

# 自定义提示模板
CUSTOM_PROMPT_TEMPLATE = """使用以下內容來回答問題。如果你不知道答案，就說你不知道，不要試圖編造答案。
上下文資訊:
{context}
問題: {question}
請基於上述上下文資訊提供答案："""

class StreamingCallbackHandler(BaseCallbackHandler):
    def __init__(self, socketio, sid):
        self.socketio = socketio
        self.sid = sid
        self.response_buffer = []
        
    def on_llm_new_token(self, token: str, **kwargs):
        self.response_buffer.append(token)
        self.socketio.emit('stream_response', {'token': token + ' '}, room=self.sid)

def create_llm(callback_handler):
    return LlamaCpp(
        model_path="llama-3.2-1b-instruct-q8_0.gguf",
        n_gpu_layers=100,
        n_batch=512,
        n_ctx=2048,
        f16_kv=True,
        callback_manager=CallbackManager([callback_handler]),
        verbose=True,
        streaming=True,
        temperature=0.1  # 降低温度以获得更加精确的答案
    )

def initialize_qa_system():
    global qa_chain
    
    try:
        # 配置参数
        CHUNK_SIZE = 1000  # 增加块大小以获取更多上下文
        CHUNK_OVERLAP = 200  # 增加重叠以提高连贯性
        MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
        PERSIST_DIRECTORY = 'db'
        
        # 初始化文档处理
        loader = PyMuPDFLoader("intel_book.pdf")
        documents = loader.load()
        print(f"加載了 {len(documents)}頁")
        
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", ".", "!", "?", ",", " ", ""],
            length_function=len
        )
        splits = text_splitter.split_documents(documents)
        print(f"創建了 {len(splits)} 個文本塊")
        
        # 初始化embeddings
        embedding_model = HuggingFaceEmbeddings(
            model_name=MODEL_NAME,
            model_kwargs={'device': 'cpu'}
        )
        
        # 创建向量存储
        vectordb = Chroma.from_documents(
            documents=splits,
            embedding=embedding_model,
            persist_directory=PERSIST_DIRECTORY
        )
        
        # 配置检索器
        retriever = vectordb.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": 4,  # 增加返回的相关文档数量
                "lambda_mult": 0.5
            }
        )
        
        # 创建初始回调处理器
        initial_callback = StreamingCallbackHandler(socketio, 'initial')
        
        # 创建自定义提示模板
        PROMPT = PromptTemplate(
            template=CUSTOM_PROMPT_TEMPLATE,
            input_variables=["context", "question"]
        )
        
        # 创建QA链
        qa_chain = RetrievalQA.from_chain_type(
            llm=create_llm(initial_callback),
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=True,
            chain_type_kwargs={
                "prompt": PROMPT,
                "verbose": True
            }
        )
        
        return True
        
    except Exception as e:
        print(f"初始化錯誤: {str(e)}")
        return False

@app.route('/', methods=['GET'])
@login_required
def home():
    return render_template('index.html', chat_history=chat_history)

@socketio.on('connect')
def handle_connect():
    print(f'Client connected: {request.sid}')

@socketio.on('ask_question')
def handle_question(data):
    try:
        question = data.get('question', '')
        if not question:
            return
        
        # 添加问题到历史记录
        chat_history.append({
            'role': 'user',
            'content': question
        })
        
        # 创建新的回调处理器
        callback_handler = StreamingCallbackHandler(socketio, request.sid)

        PROMPT = PromptTemplate(
            template=CUSTOM_PROMPT_TEMPLATE,
            input_variables=["context", "question"]
        )
        
        # 创建新的QA链实例
        temp_qa = RetrievalQA.from_chain_type(
            llm=create_llm(callback_handler),
            chain_type="stuff",
            retriever=qa_chain.retriever,
            return_source_documents=True,
            chain_type_kwargs={
                "prompt": PROMPT,
                "verbose": True
            }
        )
        
        # 获取答案
        response = temp_qa.invoke(question)
        
        # 提取答案和源文档
        answer = response['result']
        source_docs = response.get('source_documents', [])
        
        # 打印检索到的文档以进行调试
        print(f"\n檢索到 {len(source_docs)} 個相關文檔片段:")
        for i, doc in enumerate(source_docs):
            print(f"\n文檔 {i+1}:")
            print(doc.page_content[:300])
        
        # 添加回答到历史记录
        chat_history.append({
            'role': 'assistant',
            'content': answer
        })
        
        # 发送完成信号
        socketio.emit('response_complete', room=request.sid)
        
    except Exception as e:
        print(f"Error: {str(e)}")
        socketio.emit('error', {'message': str(e)}, room=request.sid)

if __name__ == '__main__':
    if initialize_qa_system():
        print("服務器啟動成功")
        socketio.run(app, debug=True)
    else:
        print("服務器啟動失敗！")