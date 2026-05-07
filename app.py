import os
import time
import base64
import hashlib
import struct
import socket
import secrets
import uuid
import xml.etree.ElementTree as ET

import requests
from dotenv import load_dotenv
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import PlainTextResponse
from Crypto.Cipher import AES

# 导入 RAG agent
from ragagent import ask_question


load_dotenv()

app = FastAPI(title="WeCom WeChat-KF Demo")

TOKEN = os.getenv("WECOM_TOKEN")
ENCODING_AES_KEY = os.getenv("WECOM_ENCODING_AES_KEY")
CORPID = os.getenv("CORPID")
APP_SECRET = os.getenv("APP_SECRET")

if not TOKEN:
    raise ValueError("缺少 WECOM_TOKEN")
if not ENCODING_AES_KEY:
    raise ValueError("缺少 WECOM_ENCODING_AES_KEY")
if not CORPID:
    raise ValueError("缺少 CORPID")
if not APP_SECRET:
    raise ValueError("缺少 APP_SECRET（微信客服Secret）")

BOOT_TIME = int(time.time())
PROCESSED_FILE = "processed_msgids.txt"
def load_processed_msgids():
    if not os.path.exists(PROCESSED_FILE):
        return set()
    with open(PROCESSED_FILE, "r", encoding="utf-8") as f:
        return set(line.strip() for line in f if line.strip())
def save_processed_msgid(msgid: str):
    with open(PROCESSED_FILE, "a", encoding="utf-8") as f:
        f.write(msgid + "\n")

PROCESSED_MSG_IDS = load_processed_msgids()

class WeComCrypto:
    def __init__(self, token: str, encoding_aes_key: str, receive_id: str):
        self.token = token
        self.receive_id = receive_id
        self.key = base64.b64decode(encoding_aes_key + "=")
        if len(self.key) != 32:
            raise ValueError("EncodingAESKey 无效，解码后必须为 32 字节")
        self.iv = self.key[:16]

    @staticmethod
    def _sha1_signature(token: str, timestamp: str, nonce: str, encrypt: str) -> str:
        items = [token, timestamp, nonce, encrypt]
        items.sort()
        raw = "".join(items).encode("utf-8")
        return hashlib.sha1(raw).hexdigest()

    @staticmethod
    def _pkcs7_unpad(data: bytes) -> bytes:
        pad_len = data[-1]
        if pad_len < 1 or pad_len > 32:
            raise ValueError("PKCS7 去填充失败")
        return data[:-pad_len]

    @staticmethod
    def _pkcs7_pad(data: bytes, block_size: int = 32) -> bytes:
        pad_len = block_size - (len(data) % block_size)
        return data + bytes([pad_len]) * pad_len

    def verify_signature(self, msg_signature: str, timestamp: str, nonce: str, encrypt: str) -> bool:
        calc = self._sha1_signature(self.token, timestamp, nonce, encrypt)
        return calc == msg_signature

    def decrypt(self, encrypt_text: str) -> str:
        cipher = AES.new(self.key, AES.MODE_CBC, self.iv)
        encrypted = base64.b64decode(encrypt_text)
        plain_padded = cipher.decrypt(encrypted)
        plain = self._pkcs7_unpad(plain_padded)

        content = plain[16:]
        xml_len = socket.ntohl(struct.unpack("I", content[:4])[0])
        xml_content = content[4:4 + xml_len]
        from_receive_id = content[4 + xml_len:].decode("utf-8")

        if from_receive_id != self.receive_id:
            raise ValueError(f"receive_id 校验失败: {from_receive_id}")

        return xml_content.decode("utf-8")


crypto = WeComCrypto(TOKEN, ENCODING_AES_KEY, CORPID)

ACCESS_TOKEN_CACHE = {
    "token": None,
    "expire_at": 0,
}


def get_kf_access_token() -> str:
    now = time.time()
    if ACCESS_TOKEN_CACHE["token"] and ACCESS_TOKEN_CACHE["expire_at"] > now:
        return ACCESS_TOKEN_CACHE["token"]

    url = "https://qyapi.weixin.qq.com/cgi-bin/gettoken"
    resp = requests.get(
        url,
        params={"corpid": CORPID, "corpsecret": APP_SECRET},
        timeout=10,
    )
    data = resp.json()
    if data.get("errcode") != 0:
        raise RuntimeError(f"获取access_token失败: {data}")

    token = data["access_token"]
    expires_in = int(data.get("expires_in", 7200))
    ACCESS_TOKEN_CACHE["token"] = token
    ACCESS_TOKEN_CACHE["expire_at"] = now + expires_in - 120
    return token


def sync_kf_msg(access_token: str, token_from_event: str, open_kfid: str, cursor: str = "") -> dict:
    url = "https://qyapi.weixin.qq.com/cgi-bin/kf/sync_msg"
    payload = {
        "token": token_from_event,
        "open_kfid": open_kfid,
        "limit": 1000,
    }
    if cursor:
        payload["cursor"] = cursor

    resp = requests.post(
        url,
        params={"access_token": access_token},
        json=payload,
        timeout=15,
    )
    data = resp.json()
    if data.get("errcode") != 0:
        raise RuntimeError(f"sync_msg失败: {data}")
    return data


def get_customer_info(access_token: str, external_userid: str, open_kfid: str) -> dict:
    """获取客户基本信息"""
    url = "https://qyapi.weixin.qq.com/cgi-bin/kf/customer/batchget"
    payload = {
        "external_userid_list": [external_userid],
        "need_enter_session_context": 1
    }
    resp = requests.post(
        url,
        params={"access_token": access_token},
        json=payload,
        timeout=10,
    )
    data = resp.json()
    if data.get("errcode") == 0:
        customer_list = data.get("customer_list", [])
        if customer_list:
            return customer_list[0]
    return {}


def send_kf_text(access_token: str, touser: str, open_kfid: str, content: str, msgid: str = "") -> dict:
    url = "https://qyapi.weixin.qq.com/cgi-bin/kf/send_msg"
    payload = {
        "touser": touser,
        "open_kfid": open_kfid,
        "msgtype": "text",
        "text": {"content": content},
    }
    if msgid:
        payload["msgid"] = msgid

    resp = requests.post(
        url,
        params={"access_token": access_token},
        json=payload,
        timeout=15,
    )
    data = resp.json()
    if data.get("errcode") != 0:
        raise RuntimeError(f"send_msg失败: {data}")
    return data


@app.get("/")
async def root():
    return {"message": "FastAPI 服务已启动"}


@app.get("/webhook/wecom")
async def verify_wecom(request: Request):
    msg_signature = request.query_params.get("msg_signature", "")
    timestamp = request.query_params.get("timestamp", "")
    nonce = request.query_params.get("nonce", "")
    echostr = request.query_params.get("echostr", "")

    if not all([msg_signature, timestamp, nonce, echostr]):
        raise HTTPException(status_code=400, detail="缺少必要参数")

    if not crypto.verify_signature(msg_signature, timestamp, nonce, echostr):
        raise HTTPException(status_code=400, detail="签名校验失败")

    try:
        plain_echo = crypto.decrypt(echostr)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"echostr 解密失败: {e}")

    return PlainTextResponse(plain_echo)


@app.post("/webhook/wecom")
async def receive_wecom(request: Request):
    msg_signature = request.query_params.get("msg_signature", "")
    timestamp = request.query_params.get("timestamp", "")
    nonce = request.query_params.get("nonce", "")
    body = await request.body()

    if not all([msg_signature, timestamp, nonce]):
        raise HTTPException(status_code=400, detail="缺少必要参数")

    try:
        xml_root = ET.fromstring(body)
        encrypt_node = xml_root.find("Encrypt")
        if encrypt_node is None or not encrypt_node.text:
            raise ValueError("请求体中缺少 Encrypt 字段")

        encrypt_text = encrypt_node.text
        if not crypto.verify_signature(msg_signature, timestamp, nonce, encrypt_text):
            raise ValueError("签名校验失败")

        plain_xml = crypto.decrypt(encrypt_text)
        print("收到微信客服回调明文：")
        print(plain_xml)

        event_root = ET.fromstring(plain_xml)
        msg_type = event_root.findtext("MsgType", "")
        event = event_root.findtext("Event", "")

        # 微信客服回调核心事件：kf_msg_or_event
        if msg_type == "event" and event == "kf_msg_or_event":
            token_from_event = event_root.findtext("Token", "")
            open_kfid = event_root.findtext("OpenKfId", "")

            if not token_from_event or not open_kfid:
                raise ValueError("微信客服回调缺少 Token 或 OpenKfId")

            access_token = get_kf_access_token()

            # 每次回调只拉一次，不做 while True
            sync_data = sync_kf_msg(
                access_token=access_token,
                token_from_event=token_from_event,
                open_kfid=open_kfid,
                cursor=""
            )

            msg_list = sync_data.get("msg_list", [])

            # 倒序处理，优先处理最新消息
            for item in reversed(msg_list):
                print("sync item =", item)

                msgid = item.get("msgid", "")
                if not msgid:
                    continue

                # 已处理过的直接跳过
                if msgid in PROCESSED_MSG_IDS:
                    continue

                # 尝试过滤服务启动前的历史消息
                msg_time = (
                    item.get("send_time")
                    or item.get("create_time")
                    or item.get("msgtime")
                    or 0
                )
                try:
                    msg_time = int(msg_time)
                except Exception:
                    msg_time = 0

                if msg_time and msg_time < BOOT_TIME:
                    PROCESSED_MSG_IDS.add(msgid)
                    save_processed_msgid(msgid)
                    continue

                msgtype = item.get("msgtype")
                if msgtype != "text":
                    PROCESSED_MSG_IDS.add(msgid)
                    save_processed_msgid(msgid)
                    continue

                text_obj = item.get("text", {}) or {}
                content = text_obj.get("content", "")

                external_userid = (
                    item.get("external_userid")
                    or item.get("sender", {}).get("userid")
                    or item.get("customer", {}).get("userid")
                )
                if not external_userid:
                    PROCESSED_MSG_IDS.add(msgid)
                    save_processed_msgid(msgid)
                    continue

                print("客户消息：", content)
                print("客户ID：", external_userid)

                # 获取客户信息
                customer_info = get_customer_info(access_token, external_userid, open_kfid)
                customer_name = customer_info.get("nickname", "客户")

                # 使用 RAG agent 生成回复
                try:
                    rag_answer = ask_question(content)
                    reply_content = f"{customer_name},您好!\n\n{rag_answer}"
                except Exception as e:
                    print(f"RAG查询失败: {e}")
                    reply_content = f"{customer_name},您好!\n\n抱歉,系统暂时无法处理您的问题,请稍后再试。"

                send_kf_text(
                    access_token=access_token,
                    touser=external_userid,
                    open_kfid=open_kfid,
                    content=reply_content
                )

                # 回复成功后落盘，防止重启后再回历史消息
                PROCESSED_MSG_IDS.add(msgid)
                save_processed_msgid(msgid)

                # 每次回调最多回复 1 条
                return PlainTextResponse("success")

            return PlainTextResponse("success")
        return PlainTextResponse("success")

    except Exception as e:
        print("回调处理异常：", repr(e))
        raise HTTPException(status_code=400, detail=f"回调处理失败: {e}")