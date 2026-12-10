export default function({parentElement}) {
  const button = parentElement.querySelector('button');
  const status = parentElement.querySelector('[role="status"]');
  // Cross the component's shadow boundary to find the complete workspace.
  const host = parentElement.getRootNode().host || parentElement;
  const workspace = host.closest('.st-key-explorer_workspace');
  const update = () => {
    button.textContent = document.fullscreenElement ? 'Exit fullscreen' : 'Enter fullscreen';
    button.disabled = !document.fullscreenEnabled || !workspace;
  };
  button.onclick = async () => {
    try {
      if (document.fullscreenElement) await document.exitFullscreen();
      // Streamlit menus live in body portals, so their ancestor must enter fullscreen too.
      else await document.documentElement.requestFullscreen();
      status.textContent = '';
    } catch (error) {
      status.textContent = 'Fullscreen could not open. Use your browser fullscreen control.';
    }
  };
  document.addEventListener('fullscreenchange', update);
  update();
  return () => document.removeEventListener('fullscreenchange', update);
}
