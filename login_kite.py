from helper import generate_and_store_session

#https://kite.zerodha.com/connect/login?v=3&api_key=m1ojh0shwqy4tc0k

if __name__ == "__main__":
    request_token = input("Paste request_token from Zerodha redirect URL: ").strip()
    token = generate_and_store_session(request_token)
    print("Saved new access_token:", token[:8] + "...")
