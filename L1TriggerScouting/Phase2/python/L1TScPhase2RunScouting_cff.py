"""Common framework and DAQ input setup for Phase-2 scouting jobs.

Call after parsing Phase2.options_cff (or options derived from it)::

    from L1TriggerScouting.Phase2.L1TScPhase2RunScouting_cff import setupPhase2Scouting
    setupPhase2Scouting(process, options)

Then configure and schedule the desired unpacker with src="rawDataCollector".

Without a broker, fileIndices selects the RAW indices to read, defaulting to
index 1. Use discoverFileIndices to find all indices for the run and lumi.
Put each index's stream00 in the first BU, followed by consecutive stream IDs
across the BUs in buBaseDir order. Use largeFiles for larger DAQSource buffers.
"""

from pathlib import Path
import re
import stat
import subprocess

import FWCore.ParameterSet.Config as cms


def _primaryFiles(options, runDir, buRunDirs):
    indices = options.fileIndices
    discover = options.discoverFileIndices
    if options.broker != "none":
        if indices or discover:
            raise ValueError("fileIndices and discoverFileIndices require broker=none")
        return []

    if indices and discover:
        raise ValueError("Choose either fileIndices or discoverFileIndices=true")
    if any(not 0 <= index < 10**12 for index in indices):
        raise ValueError("Each fileIndices value must be between 0 and 999999999999")
    if len(indices) != len(set(indices)):
        raise ValueError("fileIndices must not contain duplicates")
    phase2 = options.daqSourceMode == "ScoutingPhase2"
    if not phase2 and (discover or len(indices) > 1):
        raise ValueError("Multiple file indices and discovery require daqSourceMode=ScoutingPhase2")

    prefix = f"{runDir}_ls{options.lumiNumber:04d}_index"

    def fileName(index, stream):
        return f"{prefix}{index:012d}_stream{stream:02d}.raw"

    # Leave the implicit index 1 available as a placeholder for configs that
    # replace process.source.fileNames after calling setupPhase2Scouting.
    if not phase2 or not (indices or discover):
        index = indices[0] if indices else 1
        return [str(buRunDirs[0] / fileName(index, 0))]

    for directory in buRunDirs:
        if not directory.is_dir():
            raise ValueError(f"Missing BU run directory: {directory}")
    if discover:
        primaryPattern = re.compile(re.escape(prefix) + r"(\d{12})_stream00\.raw")
        indices = [
            int(match[1])
            for path in buRunDirs[0].iterdir()
            if (match := primaryPattern.fullmatch(path.name))
        ]
        if not indices:
            raise ValueError(f"No primary RAW files matching {prefix}*_stream00.raw in {buRunDirs[0]}")

    primaries = []
    for index in sorted(indices):
        stream = 0
        for directory, count in zip(buRunDirs, options.buNumStreams):
            for _ in range(count):
                path = directory / fileName(index, stream)
                try:
                    info = path.stat()
                except FileNotFoundError as error:
                    raise ValueError(f"Missing RAW input for index {index}: {path}") from error
                if not stat.S_ISREG(info.st_mode) or info.st_size <= 32:
                    raise ValueError(f"Empty or not a RAW input file for index {index}: {path}")
                stream += 1
        primaries.append(str(buRunDirs[0] / fileName(index, 0)))
    return primaries


def setupPhase2Scouting(process, options):
    if not options.buBaseDir or len(options.buNumStreams) != len(options.buBaseDir):
        raise ValueError("Specify one buNumStreams entry per buBaseDir (at least one BU directory)")
    if any(n <= 0 for n in options.buNumStreams):
        raise ValueError("Each buNumStreams entry must be positive")

    useBroker = options.broker != "none"
    if options.daqSourceMode == "ScoutingPhase2" and sum(options.buNumStreams) > 100:
        raise ValueError("ScoutingPhase2 supports at most 100 input streams (stream00 through stream99)")

    runDir = f"run{options.runNumber:06d}"
    buBaseDirs = options.buBaseDir
    if not useBroker:
        buBaseDirs = [str(Path(directory).absolute()) for directory in buBaseDirs]
    buRunDirs = [Path(directory) / runDir for directory in buBaseDirs]
    fileNames = _primaryFiles(options, runDir, buRunDirs)

    process.EvFDaqDirector = cms.Service("EvFDaqDirector",
        useFileBroker = cms.untracked.bool(useBroker),
        fileBrokerHostFromCfg = cms.untracked.bool(False),
        fileBrokerHost = cms.untracked.string(options.broker.split(":")[0] if useBroker else "htcp40.cern.ch"),
        fileBrokerPort = cms.untracked.string(options.broker.split(":")[1] if useBroker else "8080"),
        runNumber = cms.untracked.uint32(options.runNumber),
        baseDir = cms.untracked.string(options.fuBaseDir),
        buBaseDir = cms.untracked.string(buBaseDirs[0]),
        buBaseDirsAll = cms.untracked.vstring(*buBaseDirs),
        buBaseDirsNumStreams = cms.untracked.vint32(*options.buNumStreams),
        directorIsBU = cms.untracked.bool(False),
    )
    process.FastMonitoringService = cms.Service("FastMonitoringService")

    (Path(options.fuBaseDir) / runDir).mkdir(parents=True, exist_ok=True)
    if useBroker:
        for directory in buRunDirs:
            directory.mkdir(parents=True, exist_ok=True)
        subprocess.run(["touch", "--", buRunDirs[0] / "fu.lock"], check=False)

    # DAQSource sizes are in MiB. Keep individual reads small even when the
    # buffer must hold a large group of streams for one index.
    if options.largeFiles:
        blockSize, chunkSize, maxChunkSize = 64, 8 * 1024, 128 * 1024
    else:
        blockSize, chunkSize, maxChunkSize = 2 * 1024, 2 * 1024, 4 * 1024
    process.source = cms.Source("DAQSource",
        testing = cms.untracked.bool(True),
        dataMode = cms.untracked.string(options.daqSourceMode),
        verifyChecksum = cms.untracked.bool(True),
        useL1EventID = cms.untracked.bool(False),
        eventChunkBlock = cms.untracked.uint32(blockSize),
        eventChunkSize = cms.untracked.uint32(chunkSize),
        maxChunkSize = cms.untracked.uint32(maxChunkSize),
        numBuffers = cms.untracked.uint32(4),
        maxBufferedFiles = cms.untracked.uint32(4),
        fileListMode = cms.untracked.bool(not useBroker),
        fileListLoopMode = cms.untracked.bool(False),
        fileNames = cms.untracked.vstring(*fileNames),
    )

    return process
