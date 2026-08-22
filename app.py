import streamlit as st

from utils.authentication import (
    init_database,
    register_user,
    login_user
)

from utils.dashboard import show_dashboard


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="VoiceShield",
    page_icon="🛡️",
    layout="wide"
)


# =========================================================
# AUTHENTICATION
# =========================================================

init_database()


# =========================================================
# SESSION STATE
# =========================================================

if "logged_in" not in st.session_state:

    st.session_state.logged_in = False


if "username" not in st.session_state:

    st.session_state.username = None


# =========================================================
# LOGIN / REGISTER PAGE
# =========================================================

if not st.session_state.logged_in:

    st.title("🛡️ VoiceShield")

    st.write(
        "Please login to access the VoiceShield "
        "voice analysis system."
    )


    # =====================================================
    # LOGIN / REGISTER TABS
    # =====================================================

    login_tab, register_tab = st.tabs(
        [
            "🔑 Login",
            "📝 Register"
        ]
    )


    # =====================================================
    # LOGIN
    # =====================================================

    with login_tab:

        st.subheader("Login")


        username = st.text_input(
            "Username",
            key="login_username"
        )


        password = st.text_input(
            "Password",
            type="password",
            key="login_password"
        )


        if st.button(
            "🔐 Login",
            type="primary"
        ):

            if not username or not password:

                st.warning(
                    "Please enter username and password."
                )

            else:

                success, user = login_user(
                    username,
                    password
                )


                if success:

                    st.session_state.logged_in = True

                    st.session_state.username = user[1]

                    st.success(
                        "✅ Login successful!"
                    )

                    st.rerun()

                else:

                    st.error(
                        "❌ Invalid username or password."
                    )


    # =====================================================
    # REGISTER
    # =====================================================

    with register_tab:

        st.subheader(
            "Create Account"
        )


        new_username = st.text_input(
            "Username",
            key="register_username"
        )


        new_email = st.text_input(
            "Email",
            key="register_email"
        )


        new_password = st.text_input(
            "Password",
            type="password",
            key="register_password"
        )


        confirm_password = st.text_input(
            "Confirm Password",
            type="password",
            key="confirm_password"
        )


        if st.button(
            "📝 Create Account",
            type="primary"
        ):

            if (
                not new_username
                or not new_email
                or not new_password
            ):

                st.warning(
                    "Please fill in all fields."
                )


            elif new_password != confirm_password:

                st.error(
                    "❌ Passwords do not match."
                )


            elif len(new_password) < 6:

                st.warning(
                    "Password must contain at least "
                    "6 characters."
                )


            else:

                success, message = register_user(
                    new_username,
                    new_email,
                    new_password
                )


                if success:

                    st.success(
                        "✅ Account created successfully! "
                        "You can now login."
                    )

                else:

                    st.error(
                        f"❌ {message}"
                    )


    # =====================================================
    # STOP APPLICATION
    # =====================================================

    st.stop()


# =========================================================
# DASHBOARD
# =========================================================

show_dashboard()