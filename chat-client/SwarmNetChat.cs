// SwarmNetChat.exe: starts SwarmNet Chat (or brings up its window if it is already running).
// Compiled by setup-chat.cmd with the C# compiler that ships with Windows, so nothing extra
// is downloaded. Arguments pass through to chat_app.py (--background = tray only, --quit).
using System;
using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;
using System.Windows.Forms;

[assembly: System.Reflection.AssemblyTitle("SwarmNet Chat")]
[assembly: System.Reflection.AssemblyProduct("SwarmNet Chat")]
[assembly: System.Reflection.AssemblyDescription("Chat with the SwarmNet model")]
[assembly: System.Reflection.AssemblyVersion("0.10.2.0")]
[assembly: System.Reflection.AssemblyFileVersion("0.10.2.0")]

static class SwarmNetChatLauncher
{
    [DllImport("shell32.dll", CharSet = CharSet.Unicode)]
    static extern int SetCurrentProcessExplicitAppUserModelID(string appID);

    [STAThread]
    static int Main(string[] args)
    {
        SetCurrentProcessExplicitAppUserModelID("Wildland.SwarmNetChat");
        string root = Path.GetDirectoryName(Application.ExecutablePath);
        // The ready-made download carries its own Python; an install from the repo uses .venv.
        string pyw = Path.Combine(root, @"python\pythonw.exe");
        if (!File.Exists(pyw)) pyw = Path.Combine(root, @".venv\Scripts\pythonw.exe");
        string app = Path.Combine(root, "chat_app.py");
        if (!File.Exists(pyw) || !File.Exists(app))
        {
            MessageBox.Show("SwarmNet Chat isn't fully installed in\n" + root + "\n\nRun setup-chat.cmd again.",
                            "SwarmNet Chat", MessageBoxButtons.OK, MessageBoxIcon.Warning);
            return 1;
        }
        string argLine = "\"" + app + "\"";
        foreach (string a in args) argLine += " \"" + a.Replace("\"", "") + "\"";
        ProcessStartInfo psi = new ProcessStartInfo(pyw, argLine);
        psi.WorkingDirectory = root;
        psi.UseShellExecute = false;
        psi.CreateNoWindow = true;
        try { Process.Start(psi); }
        catch (Exception e)
        {
            MessageBox.Show("Couldn't start SwarmNet Chat:\n" + e.Message, "SwarmNet Chat",
                            MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
        return 0;
    }
}
