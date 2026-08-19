# Vercel WSGI / ASGI Handler 호환
def app(environ, start_response):
    status = '200 OK'
    response_headers = [('Content-type', 'text/html; charset=utf-8')]
    start_response(status, response_headers)
    try:
        with open("index.html", "r", encoding="utf-8") as f:
            content = f.read()
        return [content.encode('utf-8')]
    except Exception as e:
        return [b"Battery SOH Doctor Service is running."]

application = app
handler = app
