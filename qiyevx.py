import json
import os
import requests
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

load_dotenv()

CORPID = os.getenv("CORPID")
CORPSECRET = os.getenv("CORPSECRET")
AGENTID = os.getenv("AGENTID")

app = FastAPI(title="WeCom Agent Demo")


def get_access_token():
    """获取企业微信 access_token"""
    url = f"https://qyapi.weixin.qq.com/cgi-bin/gettoken?corpid={CORPID}&corpsecret={CORPSECRET}"
    response = requests.get(url, timeout=10)
    result = response.json()

    if result.get("errcode") == 0:
        return result.get("access_token")
    raise Exception(f"获取 access_token 失败：{result.get('errmsg')}")


def send_text_message(access_token, touser, content):
    """发送文本消息"""
    url = f"https://qyapi.weixin.qq.com/cgi-bin/message/send?access_token={access_token}"
    data = {
        "touser": touser,
        "msgtype": "text",
        "agentid": int(AGENTID),
        "text": {
            "content": content
        },
        "safe": 0
    }

    response = requests.post(url, json=data, timeout=10)
    result = response.json()

    if result.get("errcode") != 0:
        raise Exception(f"发送文本消息失败：{result.get('errmsg')}")
    return result


class SendMessageRequest(BaseModel):
    touser: str
    content: str


@app.get("/")
def root():
    return {"message": "FastAPI 服务已启动"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/webhook/wecom")
def verify_wecom():
    """
    先做一个最简单的 GET 路由，方便你测试公网是否可访问。
    后面如果你要正式接企业微信回调，再补签名校验和解密。
    """
    return PlainTextResponse("wecom webhook ok")


@app.post("/send")
def send_message(req: SendMessageRequest):
    """
    手动调用这个接口给企业微信用户发消息
    """
    try:
        access_token = get_access_token()
        result = send_text_message(access_token, req.touser, req.content)
        return {
            "success": True,
            "result": result
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))