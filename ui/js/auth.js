import { $, api } from "./util.js";

const LINK_PREFIX = "#access=";

function askForPassword() {
  const dialog = $("signIn");
  if (dialog.open) return;
  dialog.addEventListener("cancel", (event) => event.preventDefault());
  $("signInForm").onsubmit = async (event) => {
    event.preventDefault();
    try {
      await api.post("/api/auth/login", { token: $("signInPassword").value });
      location.reload();
    } catch (err) {
      $("signInError").textContent = err.message;
    }
  };
  dialog.showModal();
}

/** True once this browser may use the app. A link from the console signs in by itself. */
export async function signIn() {
  window.addEventListener("signed-out", askForPassword);
  if (location.hash.startsWith(LINK_PREFIX)) {
    const token = decodeURIComponent(location.hash.slice(LINK_PREFIX.length));
    history.replaceState(null, "", location.pathname); // keeps the password out of the history
    await api.post("/api/auth/login", { token }).catch(() => {});
  }
  const status = await api.get("/api/auth/status").catch(() => ({ signed_in: true }));
  if (!status.signed_in) askForPassword();
  return status.signed_in;
}
