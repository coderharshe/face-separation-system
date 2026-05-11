"use client";

import { useState } from "react";
import { FolderUp, FolderDown, Users, Play, Shield, Settings2, Link as LinkIcon, CheckCircle2 } from "lucide-react";
import { motion } from "framer-motion";

export default function Dashboard() {
  const [inputLink, setInputLink] = useState("");
  const [outputLink, setOutputLink] = useState("");
  const [exemplarsLink, setExemplarsLink] = useState("");
  const [isProcessing, setIsProcessing] = useState(false);
  const [isSuccess, setIsSuccess] = useState(false);

  const handleStart = (e: React.FormEvent) => {
    e.preventDefault();
    setIsProcessing(true);
    
    // Simulate API call
    setTimeout(() => {
      setIsProcessing(false);
      setIsSuccess(true);
      setTimeout(() => setIsSuccess(false), 3000);
    }, 2000);
  };

  return (
    <div className="min-h-screen bg-neutral-950 text-neutral-100 font-sans selection:bg-blue-500/30">
      {/* Background gradients */}
      <div className="fixed inset-0 z-0 overflow-hidden pointer-events-none">
        <div className="absolute top-[-20%] left-[-10%] w-[50%] h-[50%] rounded-full bg-blue-600/10 blur-[120px]" />
        <div className="absolute bottom-[-20%] right-[-10%] w-[50%] h-[50%] rounded-full bg-purple-600/10 blur-[120px]" />
      </div>

      <div className="relative z-10 max-w-5xl mx-auto px-6 py-12 lg:py-20 flex flex-col min-h-screen">
        
        {/* Header */}
        <header className="mb-16">
          <div className="flex items-center gap-3 mb-4">
            <div className="p-3 bg-neutral-900 rounded-xl border border-neutral-800 shadow-inner">
              <Shield className="w-6 h-6 text-blue-400" />
            </div>
            <div>
              <h1 className="text-3xl font-bold tracking-tight bg-gradient-to-r from-white to-neutral-400 bg-clip-text text-transparent">
                ClusterFace Engine
              </h1>
              <p className="text-sm text-neutral-400 mt-1">Google Drive Integration</p>
            </div>
          </div>
          <p className="text-neutral-400 max-w-2xl leading-relaxed">
            Automate your face clustering pipeline directly from the cloud. Paste your Google Drive editable folder links below, and our AI will organize your photos seamlessly.
          </p>
        </header>

        {/* Main Content */}
        <div className="grid lg:grid-cols-[1fr_350px] gap-8 flex-1 items-start">
          
          {/* Form Section */}
          <motion.div 
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.5 }}
            className="bg-neutral-900/50 backdrop-blur-xl rounded-2xl border border-neutral-800 p-8 shadow-2xl"
          >
            <form onSubmit={handleStart} className="space-y-8">
              
              {/* Input Folder */}
              <div className="space-y-3">
                <label className="flex items-center gap-2 text-sm font-medium text-neutral-300">
                  <div className="w-8 h-8 rounded-lg bg-blue-500/10 flex items-center justify-center border border-blue-500/20">
                    <FolderUp className="w-4 h-4 text-blue-400" />
                  </div>
                  Input Folder Link
                </label>
                <div className="relative">
                  <LinkIcon className="absolute left-4 top-1/2 -translate-y-1/2 w-5 h-5 text-neutral-500" />
                  <input 
                    type="url"
                    required
                    placeholder="https://drive.google.com/drive/folders/..."
                    value={inputLink}
                    onChange={(e) => setInputLink(e.target.value)}
                    className="w-full bg-neutral-950 border border-neutral-800 rounded-xl py-3 pl-12 pr-4 text-sm text-neutral-200 placeholder:text-neutral-600 focus:outline-none focus:border-blue-500 focus:ring-1 focus:ring-blue-500 transition-all"
                  />
                </div>
                <p className="text-xs text-neutral-500 ml-1">The Google Drive folder containing your raw, unsorted photos.</p>
              </div>

              {/* Output Folder */}
              <div className="space-y-3">
                <label className="flex items-center gap-2 text-sm font-medium text-neutral-300">
                  <div className="w-8 h-8 rounded-lg bg-purple-500/10 flex items-center justify-center border border-purple-500/20">
                    <FolderDown className="w-4 h-4 text-purple-400" />
                  </div>
                  Output Folder Link
                </label>
                <div className="relative">
                  <LinkIcon className="absolute left-4 top-1/2 -translate-y-1/2 w-5 h-5 text-neutral-500" />
                  <input 
                    type="url"
                    required
                    placeholder="https://drive.google.com/drive/folders/..."
                    value={outputLink}
                    onChange={(e) => setOutputLink(e.target.value)}
                    className="w-full bg-neutral-950 border border-neutral-800 rounded-xl py-3 pl-12 pr-4 text-sm text-neutral-200 placeholder:text-neutral-600 focus:outline-none focus:border-purple-500 focus:ring-1 focus:ring-purple-500 transition-all"
                  />
                </div>
                <p className="text-xs text-neutral-500 ml-1">An empty Google Drive folder where the sorted person folders will be created.</p>
              </div>

              {/* Exemplars Folder */}
              <div className="space-y-3">
                <label className="flex items-center gap-2 text-sm font-medium text-neutral-300">
                  <div className="w-8 h-8 rounded-lg bg-emerald-500/10 flex items-center justify-center border border-emerald-500/20">
                    <Users className="w-4 h-4 text-emerald-400" />
                  </div>
                  Exemplars Folder Link
                </label>
                <div className="relative">
                  <LinkIcon className="absolute left-4 top-1/2 -translate-y-1/2 w-5 h-5 text-neutral-500" />
                  <input 
                    type="url"
                    required
                    placeholder="https://drive.google.com/drive/folders/..."
                    value={exemplarsLink}
                    onChange={(e) => setExemplarsLink(e.target.value)}
                    className="w-full bg-neutral-950 border border-neutral-800 rounded-xl py-3 pl-12 pr-4 text-sm text-neutral-200 placeholder:text-neutral-600 focus:outline-none focus:border-emerald-500 focus:ring-1 focus:ring-emerald-500 transition-all"
                  />
                </div>
                <p className="text-xs text-neutral-500 ml-1">A separate folder to store the best face crop (identity key) for each person.</p>
              </div>

              <div className="pt-4 border-t border-neutral-800">
                <button
                  type="submit"
                  disabled={isProcessing}
                  className={`w-full flex items-center justify-center gap-2 py-4 rounded-xl font-medium transition-all duration-300 ${
                    isSuccess 
                      ? "bg-emerald-500/20 text-emerald-400 border border-emerald-500/50" 
                      : "bg-white text-neutral-950 hover:bg-neutral-200 shadow-[0_0_20px_rgba(255,255,255,0.1)] hover:shadow-[0_0_30px_rgba(255,255,255,0.2)]"
                  } disabled:opacity-70 disabled:cursor-not-allowed`}
                >
                  {isProcessing ? (
                    <>
                      <div className="w-5 h-5 border-2 border-neutral-950/30 border-t-neutral-950 rounded-full animate-spin" />
                      Connecting to Drive...
                    </>
                  ) : isSuccess ? (
                    <>
                      <CheckCircle2 className="w-5 h-5" />
                      Job Queued Successfully
                    </>
                  ) : (
                    <>
                      <Play className="w-5 h-5 fill-current" />
                      Start Clustering Process
                    </>
                  )}
                </button>
              </div>
            </form>
          </motion.div>

          {/* Status / Info Panel */}
          <motion.div 
            initial={{ opacity: 0, x: 20 }}
            animate={{ opacity: 1, x: 0 }}
            transition={{ duration: 0.5, delay: 0.1 }}
            className="space-y-6"
          >
            <div className="bg-neutral-900/30 rounded-2xl border border-neutral-800/50 p-6">
              <h3 className="text-sm font-semibold text-neutral-200 flex items-center gap-2 mb-4">
                <Settings2 className="w-4 h-4 text-neutral-400" />
                System Status
              </h3>
              
              <div className="space-y-4">
                <div className="flex justify-between items-center text-sm">
                  <span className="text-neutral-500">AI Engine</span>
                  <span className="flex items-center gap-1.5 text-emerald-400 bg-emerald-400/10 px-2 py-1 rounded-md text-xs font-medium border border-emerald-400/20">
                    <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-pulse" />
                    Online
                  </span>
                </div>
                <div className="flex justify-between items-center text-sm">
                  <span className="text-neutral-500">Drive API</span>
                  <span className="flex items-center gap-1.5 text-emerald-400 bg-emerald-400/10 px-2 py-1 rounded-md text-xs font-medium border border-emerald-400/20">
                    <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-pulse" />
                    Ready
                  </span>
                </div>
                <div className="flex justify-between items-center text-sm">
                  <span className="text-neutral-500">Clustering Model</span>
                  <span className="text-neutral-300">DBSCAN (eps: 0.40)</span>
                </div>
                <div className="flex justify-between items-center text-sm">
                  <span className="text-neutral-500">Face Recognition</span>
                  <span className="text-neutral-300">ArcFace (buffalo_l)</span>
                </div>
              </div>
            </div>

            <div className="bg-blue-500/5 rounded-2xl border border-blue-500/10 p-6">
              <h3 className="text-sm font-semibold text-blue-400 mb-3">Permissions Required</h3>
              <p className="text-xs text-neutral-400 leading-relaxed">
                Ensure that all provided Google Drive links are set to <strong>"Anyone with the link can edit"</strong>. This allows the system to read the input photos and automatically create the output folders and exemplar crops on your behalf.
              </p>
            </div>
          </motion.div>
          
        </div>
      </div>
    </div>
  );
}
