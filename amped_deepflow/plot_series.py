import json
import csv
import matplotlib.pyplot as plt
import datetime
import os
import pickle

plotOnly_skipProcessing = False

DP_intra = 1
DP_inter = 1
TP_intra = 4
TP_inter = 1
PP_intra = 1
PP_inter = 1

import tkinter as tk
from tkinter import filedialog

class commonFunctions():

    def list_files(directory_path):
        file_list = [
            f
            for f in os.listdir(directory_path)
            if os.path.isfile(os.path.join(directory_path, f))
        ]
        return file_list

    def plot_time_domain(
        numPlots=1,
        dataX=[],
        dataY=[],
        xLabel=[],
        yLabel=[],
        pltTitles=[],
        showLabels=[],
        seriesName=[],
        share_xaxis=True
    ):

        if numPlots == 1:
            plt_dataY = dataY
        else:
            plt_dataY = []
            for i in range(numPlots):
                plt_dataY.append(dataY[i])

        # First subplot (single series)
        fig, axs = plt.subplots(numPlots, 1, figsize=(16, 9), sharex=share_xaxis)

        for i in range(numPlots):

            if len(dataX) > 1:
                x = dataX[i]
            else:
                x = dataX[0]

            if isinstance(plt_dataY[i][0], int):
                print("Single series")
                axs[i].step(
                    x,
                    plt_dataY[i],
                    where="post",
                    label=seriesName[i],
                    color="blue",
                )
            else:
                print("Multi plots")
                for multiPlots in range(len(plt_dataY[i])):
                    axs[i].step(
                        x,
                        plt_dataY[i][multiPlots],
                        where="post",
                        label=seriesName[i][multiPlots],
                    )

            if showLabels[i] == True:
                prevVal = 0
                for xy in zip(x, plt_dataY[i]):  # <--
                    # axs[i].annotate("(%s, %s)" % xy, xy=xy, textcoords="data")  # <--
                    if xy[1] > 5:
                        if xy[1] != prevVal:
                            axs[i].annotate("(%.2f)" % xy[1], xy=xy, textcoords="data")  # <--

                    prevVal = xy[1]

            axs[i].set_title(pltTitles[i])
            axs[i].set_xlabel(xLabel[0])
            axs[i].set_ylabel(yLabel[i])
            axs[i].legend()
            axs[i].autoscale(enable=True, axis="x", tight=True)
            axs[i].tick_params(labelbottom=True)

            # plt.setp(axs[i].get_xticklabels(), visible=True)

        plt.subplots_adjust(wspace=0, hspace=0.05)
        plt.tight_layout()

        return plt

    def display_plots():
        plt.show()

class nsys_parse_datafiles():
    def __init__(self) -> None:
        # self.NSYS_PROFILE_DIR="DP_4_1_TP_1_1_PP_1_1"
        self.NSYS_PROFILE_DIR = (
            f"DP_{DP_intra}_{DP_inter}_TP_{TP_intra}_{TP_inter}_PP_{PP_intra}_{PP_inter}"
        )
        # self.NSYS_PROFILE_DIR = "slurm_DP_4_1"
        # self.NSYS_PROFILE_DIR = "slurm_testProfile"

        current_directory = os.getcwd()
        self.script_directory = os.path.dirname(os.path.abspath(__file__))
        self.json_file_path = (
            self.script_directory
            + os.sep
            + "output_files"
            + os.sep
            + "nsys_profiles"
            + os.sep
            + self.NSYS_PROFILE_DIR
        )

        self.ncclList = []
        self.nvtx_event_list = []
        self.cuda_event_list = []
        self.cuda_reduce_list = []
        self.string_event_list = []
        self.nvtx_nccl_list = []
        self.ap_nvtx = []

        self.main()

    def load_and_filter_json(self, file_path, file_name):

        strVal = {}

        with open(file_path + os.sep + file_name, "r") as json_file:

            for line in json_file:
                temp_data = json.loads(line)

                if '"type":"String"' in line:
                    # for field in list(temp_data["String"].keys()):
                    #    temp_data[f"String_{field}"] = temp_data["String"][field]
                    self.string_event_list.append(temp_data)

                    if "ncclKernel_AllReduce_RING_LL_Sum_float(ncclDevComm" in line:
                        strVal["ncclKernel_AllReduce_RING_LL_Sum_float()"] = int(temp_data["id"])
                    elif "ncclKernel_AllReduce_RING_LL_Sum_float" in line:
                        strVal["ncclKernel_AllReduce_RING_LL_Sum_float"] = int(temp_data["id"])
                    elif "sum_and_scatter" in line:
                        strVal["sum_and_scatter"] = int(temp_data["id"])
                    elif "ncclKernel_AllReduce_RING_LL_Sum_half(ncclDevComm" in line:
                        strVal["ncclKernel_AllReduce_RING_LL_Sum_half()"] = (
                            int(temp_data["id"])
                        )
                    elif "ncclKernel_AllReduce_RING_LL_Sum_half" in line:
                        strVal["ncclKernel_AllReduce_RING_LL_Sum_half"] = int(
                            temp_data["id"]
                        )
                    elif "ncclInitKernelsForDevice" in line:
                        strVal["ncclInitKernelsForDevice"] = int(temp_data["id"])
                    elif "ncclCommInitRankFunc" in line:
                        strVal["ncclCommInitRankFunc"] = int(temp_data["id"])
                    elif "ncclAsyncJobMain" in line:
                        strVal["ncclAsyncJobMain"] = int(temp_data["id"])
                    elif "cudaStreamSynchronize" in line:
                        strVal["cudaStreamSynchronize"] = int(temp_data["id"])

                    """{"type":"String","id":"210","value":"ncclKernel_AllReduce_RING_LL_Sum_float(ncclDevComm *, unsigned long, ncclWork *)"}
                    {"type":"String","id":"211","value":"ncclKernel_AllReduce_RING_LL_Sum_float"}
                    {"type":"String","id":"268","value":"sum_and_scatter"}
                    {"type":"String","id":"275","value":"ncclKernel_AllReduce_RING_LL_Sum_half(ncclDevComm *, unsigned long, ncclWork *)"}
                    {"type":"String","id":"276","value":"ncclKernel_AllReduce_RING_LL_Sum_half"}
                    {"type":"String","id":"817","value":"ncclInitKernelsForDevice(int, unsigned long*)"}
                    {"type":"String","id":"818","value":"ncclCommInitRankFunc(ncclAsyncJob*)"}
                    {"type":"String","id":"819","value":"ncclAsyncJobMain(void*)"}
                    {"type":"String","id":"2408","value":"cudaStreamSynchronize"}"""

                elif '"NvtxEvent"' in line:
                    for field in list(temp_data["NvtxEvent"].keys()):
                        temp_data[f"NvtxEvent_{field}"] = temp_data["NvtxEvent"][field]
                    self.nvtx_event_list.append(temp_data)

                    if int(temp_data["NvtxEvent_DomainId"]) == 2:
                        self.nvtx_nccl_list.append(temp_data)
                    elif 'NCCL Progress' in temp_data["NvtxEvent"]:
                        self.nvtx_nccl_list.append(temp_data)
                    elif '"Text":"nccl:' in line:
                        self.nvtx_nccl_list.append(temp_data)
                    elif 'reduce' in line:
                        self.nvtx_nccl_list.append(temp_data)

                    if '"Text":"nccl:' in line and (not "coalesced" in line):
                        temp2 = temp_data["NvtxEvent"]
                        ncclListText = temp2["Text"]

                        splitData = ncclListText.split(",")
                        temp2["Text_type"] = splitData[0]
                        temp2["Text_op_id"] = splitData[1]
                        dbBracPos_start = ncclListText.find("[[")
                        dbBracPos_end = ncclListText.find("]]")
                        bracsPos_start = ncclListText.find("[(")
                        bracsPos_end = ncclListText.find(")]")

                        temp2["Text_sizes"] = ncclListText[
                            dbBracPos_start + 2 : dbBracPos_end
                        ]
                        temp2["Text_input_op_ids"] = ncclListText[
                            bracsPos_start + 2 : bracsPos_end
                        ]

                        dims = temp2["Text_sizes"].split(",")
                        oDim = 1
                        for cDim in dims:
                            if isinstance(cDim, int):
                                oDim = oDim * cDim
                            else:
                                oDim = oDim * int(cDim)

                        temp2["Text_sizes_dim"] = oDim
                        temp2["Text_sizes_bytes"] = (
                            oDim * 2
                        )  # Hack, no idea why it reports different number of bytes !!!
                        self.ncclList.append(temp2)

                    skip_temp = True
                    if ':"AP:' in line and not skip_temp:
                        temp2 = temp_data["NvtxEvent"]
                        apListText = temp2["Text"]

                        splitData = apListText.split(":")

                        temp2["Text_Rank"] = splitData[1]
                        temp2["Text_dType"] = splitData[2]

                        bracsPos_start = splitData[3].find("([")
                        bracsPos_end = splitData[3].find("])")
                        temp2["Text_sizes"] = splitData[3][
                            bracsPos_start + 2 : bracsPos_end
                        ]
                        temp2["Text_parallelType"] = splitData[4]
                        temp2["Text_fromFile"] = splitData[5]
                        temp2["Text_fromFunc"] = splitData[6]

                        dims = temp2["Text_sizes"].split(",")
                        oDim = 1
                        for cDim in dims:
                            if isinstance(cDim, int):
                                oDim = oDim * cDim
                            else:
                                oDim = oDim * int(cDim)

                        temp2["Text_sizes_dim"] = oDim
                        temp2["Text_sizes_bytes"] = (
                            oDim * 2
                        )  # Hack, no idea why it reports different number of bytes !!!

                        self.ap_nvtx.append(temp2)

                elif '"CudaEvent"' in line:
                    for field in list(temp_data["CudaEvent"].keys()):
                        temp_data[f"CudaEvent_{field}"] = temp_data["CudaEvent"][field]
                    self.cuda_event_list.append(temp_data)

                    # if 'reduce' in line:
                    #    self.cuda_reduce_list.append(temp_data)

        self.csvFileWriter(file_path, f"{file_name[:-5]}_ncclList", self.ncclList)
        self.csvFileWriter(
            file_path, f"{file_name[:-5]}_nvtxList", self.nvtx_event_list
        )
        self.csvFileWriter(
            file_path, f"{file_name[:-5]}_cudaList", self.cuda_event_list
        )
        self.csvFileWriter(file_path, f"{file_name[:-5]}_nvtx_nccl", self.nvtx_nccl_list)

        if not skip_temp:
            self.csvFileWriter(file_path, f"{file_name[:-5]}_ap", self.ap_nvtx)
        # csvFileWriter(file_path, f"{file_name[:-5]}_stringList", string_event_list)

        return 0

    def process_data_for_plots(self, dataList):

        time_points = []
        comm_series_status = []
        large_comm_status = []
        comp_series_status = []
        dataVolume_list = []

        prev_endTimeStamp = 0
        temp_first_iter = 0
        for row in dataList:

            # if temp_first_iter < 8:
            #    temp_first_iter += 1
            #    prev_endTimeStamp = row["EndTimestamp"]
            #    continue

            time_points.extend(
                [
                    datetime.datetime.fromtimestamp(
                        (int(prev_endTimeStamp)) / (10**9)
                    ),
                    datetime.datetime.fromtimestamp(
                        (int(row["Timestamp"])) / (10**9)),
                ]
            )
            dataVolume_list.extend([0, 0])
            comm_series_status.extend([0, 0])
            comp_series_status.extend([1, 1])
            large_comm_status.extend([0, 0])

            time_points.extend(
                [
                    datetime.datetime.fromtimestamp(
                        (int(row["Timestamp"])) / (10**9)
                    ),
                    datetime.datetime.fromtimestamp(
                        (int(row["EndTimestamp"])) / (10**9)
                    ),
                ]
            )
            comm_series_status.extend([1, 1])
            comp_series_status.extend([0, 0])
            if int(row["Text_sizes_bytes"]) > 4100 * 2:
                dataVolume_list.extend(
                    [
                        int(row["Text_sizes_bytes"]) / (1024 * 1024),
                        int(row["Text_sizes_bytes"]) / (1024 * 1024),
                    ]
                )
                large_comm_status.extend([1, 1])
            else:
                dataVolume_list.extend([0, 0])
                large_comm_status.extend([0, 0])

            prev_endTimeStamp = row["EndTimestamp"]
            # writer.writerow([row[field] if field in row else 0 for field in headerRow])

        dataPoints = {}
        dataPoints["time_points"] = time_points
        dataPoints["comm_series_status"] = comm_series_status
        dataPoints["large_comm_status"] = large_comm_status
        dataPoints["dataVolume_list"] = dataVolume_list
        dataPoints["comp_series_status"] = comp_series_status

        return dataPoints

    def csvFileWriter(self, filePath, tag, dataList):

        headerRow = set(list(dataList[0].keys()))

        for row in dataList:
            # fields = list(row.keys())
            for element in row.keys():
                headerRow.add(element)

        print(headerRow)

        with open(f"{filePath}{os.sep}{tag}.csv", "w", newline="") as csv_file:
            writer = csv.writer(csv_file, escapechar="\\")
            writer.writerow(headerRow)
            # Write each data row to the CSV file
            for row in dataList:
                writer.writerow([row[field] if field in row else 0 for field in headerRow])

    def main(self):
        # Example usage:
        filesInDir = commonFunctions.list_files(directory_path=self.json_file_path)

        json_nsys_file = ""

        for cFile in filesInDir:
            if ".json" in cFile:
                json_nsys_file_path = self.json_file_path + os.sep + cFile
                json_nsys_file = cFile

        filtered_data = self.load_and_filter_json(
            self.json_file_path, json_nsys_file
        )

        # print(filtered_data)


class ampedDeepFlow_processFiles():

    def __init__(self) -> None:

        self.DIR_TIME_SERIES = (
            f"DP_{DP_intra}_{DP_inter}_TP_{TP_intra}_{TP_inter}_PP_{PP_intra}_{PP_inter}"
        )

        # self.DIR_TIME_SERIES = f"DP_4_{DP_inter}_TP_4_{TP_inter}_PP_{PP_intra}_{PP_inter}"

        current_directory = os.getcwd()
        self.script_directory = os.path.dirname(os.path.abspath(__file__))

        self.outputDir = (
            self.script_directory
            + os.sep
            + "output_files"
            + os.sep
            + "amped_deepflow"
            + os.sep
            + self.DIR_TIME_SERIES
        )

        self.main()

    def read_csv_and_convert_to_tuples(self, file_path):
        data_tuples = []

        with open(file_path, "r") as csv_file:
            csv_reader = csv.reader(csv_file)

            # Skip the first row (header)
            next(csv_reader)
            next(csv_reader)
            
            for row in csv_reader:
                # Adjust the column indices based on your CSV file structure
                tLayerName = str(row[0]).strip("'")
                tLayerType = str(row[1]).strip("'").strip(" '")
                tStartTime = float(row[2])
                tEndTime = float(row[3])
                tDuration = float(row[4])

                # Checking if the last column is a string or an integer
                if not "NONE" in row[5]:
                    # print(row[5])
                    tBtyesToTransfer = float(row[5].strip(" "))
                else:
                    tBtyesToTransfer = 0

                tCollectiveType = str(row[7]).strip("'").strip(" '")
                tParallelism = str(row[7]).strip("'").strip(" '")
                tCommLocality = str(row[8]).strip("'").strip(" '")

                if len(row) == 10:
                    # print(row[9])
                    tCommDegree = float(row[9].strip(" "))
                else:
                    tCommDegree = 0

                tuple_data = (
                    tLayerName,
                    tLayerType,
                    tStartTime,
                    tEndTime,
                    tDuration,
                    tBtyesToTransfer,
                    tCollectiveType,
                    tParallelism,
                    tCommLocality,
                    tCommDegree,
                )
                data_tuples.append(tuple_data)

        return data_tuples

    def process_data_for_plots(self, data):

        time_points = []
        comm_series_status = []
        comp_series_status = []

        tp_comm_series_status = []
        dp_comm_series_status = []
        pp_comm_series_status = []

        dataVolume = []

        bw_util = []

        for (
            layer,
            dType,
            start_time,
            end_time,
            time_duration,
            dVolume,
            _,
            pType,
            _,
            pDegree,
        ) in data:

            time_points.extend(
                [
                    datetime.datetime.fromtimestamp(start_time),
                    datetime.datetime.fromtimestamp(end_time),
                ]
            )

            intra_node_BW = 1200000000000 / 8
            total_intra_node_BW = (
                19200000000000 / 8
            )  # This is multiple of number of GPUs per node times intra node BW

            if dType == "Comm":
                comm_series_status.extend([1, 1])
                comp_series_status.extend([0, 0])
                testBWUtil = (dVolume) / (time_duration)

                dataVolume.extend([(dVolume) / (1024 * 1024), (dVolume) / (1024 * 1024)])

                if pType == "DP":
                    dp_comm_series_status.extend([1, 1])
                    tp_comm_series_status.extend([0, 0])
                    pp_comm_series_status.extend([0, 0])
                    # Manually adding /2 because in training.py for DP it sends bits
                    bw_util_percent = ((testBWUtil / 8) / (intra_node_BW * DP_intra)) * 100
                elif pType == "TP":
                    tp_comm_series_status.extend([1, 1])
                    dp_comm_series_status.extend([0, 0])
                    pp_comm_series_status.extend([0, 0])
                    bw_util_percent = (
                        testBWUtil * 2 / (total_intra_node_BW * TP_intra)
                    ) * 100
                elif pType == "PP":
                    pp_comm_series_status.extend([1, 1])
                    tp_comm_series_status.extend([0, 0])
                    dp_comm_series_status.extend([0, 0])
                    bw_util_percent = (testBWUtil / (intra_node_BW / 1)) * 100
                else:
                    tp_comm_series_status.extend([0, 0])
                    dp_comm_series_status.extend([0, 0])
                    pp_comm_series_status.extend([0, 0])

                bw_util.extend([bw_util_percent, bw_util_percent])
            else:
                dataVolume.extend([0, 0])
                comm_series_status.extend([0, 0])
                comp_series_status.extend([1, 1])
                bw_util.extend([0, 0])

                tp_comm_series_status.extend([0, 0])
                dp_comm_series_status.extend([0, 0])
                pp_comm_series_status.extend([0, 0])

        dataPoints = {}
        dataPoints["time_points"] = time_points
        dataPoints["comm_series_status"] = comm_series_status
        dataPoints["tp_comm_series_status"] = tp_comm_series_status
        dataPoints["dp_comm_series_status"] = dp_comm_series_status
        dataPoints["pp_comm_series_status"] = pp_comm_series_status
        dataPoints["dataVolume"] = dataVolume
        dataPoints["bw_util"] = bw_util
        dataPoints["comp_series_status"] = comp_series_status

        return dataPoints

    def main(self):

        filesInDir = commonFunctions.list_files(directory_path=self.outputDir)

        timeSeriesFile = ""
        timeSeriesFile_singleGPU = ""

        for cFile in filesInDir:
            if "_time_series.csv" in cFile:
                timeSeriesFile = self.outputDir + os.sep + cFile
            elif "_time_series_single_GPU.csv" in cFile:
                timeSeriesFile_singleGPU = self.outputDir + os.sep + cFile

        print(timeSeriesFile)
        print(timeSeriesFile_singleGPU)

        self.dataList = self.read_csv_and_convert_to_tuples(timeSeriesFile)

def saveFigureAndData(filePath, tag, dataX = [], dataY = [], header = [], figHandle = None):

    with open(f"{filePath}{os.sep}{tag}.csv", "w", newline="") as csv_file:
        writer = csv.writer(csv_file, escapechar="\\")

        for i in range(len(header)):
            writer.writerow(header[i])
            writer.writerow(dataX[i])
            writer.writerow(dataY[i])
            writer.writerow("")
            writer.writerow("")

        for i in range(len(header)):
            writer.writerow(header[i])

            _dataX = [dataX[i][x] for x, e in enumerate(dataY[i]) if e != 0]
            _dataY = [e for x, e in enumerate(dataY[i]) if e != 0]

            writer.writerow(_dataX)
            writer.writerow(_dataY)
            writer.writerow("")
            writer.writerow("")

        if figHandle != None:
            figHandle.savefig(f"{filePath}{os.sep}{tag}.png")

if __name__ == "__main__":

    """root = tk.Tk()
    root.withdraw()

    file_path = filedialog.askopenfilename()

    print(file_path)"""

    script_directory = os.path.dirname(os.path.abspath(__file__))
    pickleDIr = f"{script_directory}{os.sep}processed_data{os.sep}DP_{DP_intra}_{DP_inter}_TP_{TP_intra}_{TP_inter}_PP_{PP_intra}_{PP_inter}"

    if plotOnly_skipProcessing:
        checkPickl = False
        nsysExists = os.path.exists(f"{pickleDIr}{os.sep}nsys_data.pkl")
        analyticalExists = os.path.exists(f"{pickleDIr}{os.sep}analytical_data.pkl")

        if nsysExists and analyticalExists:
            checkPickl = True
    else:
        checkPickl = False

    if not checkPickl:
        nsys = nsys_parse_datafiles()
        analyticalProfile = ampedDeepFlow_processFiles()

        if not os.path.exists(pickleDIr):
            os.mkdir(pickleDIr)

        with open(f"{pickleDIr}{os.sep}nsys_data.pkl", "wb") as outp:
            pickle.dump(nsys, outp, pickle.HIGHEST_PROTOCOL)

        with open(f"{pickleDIr}{os.sep}analytical_data.pkl", "wb") as outp:
            pickle.dump(analyticalProfile, outp, pickle.HIGHEST_PROTOCOL)
    else:
        with open(f"{pickleDIr}{os.sep}nsys_data.pkl", "rb") as inp:
            nsys = pickle.load(inp)

        with open(f"{pickleDIr}{os.sep}analytical_data.pkl", "rb") as inp:
            analyticalProfile = pickle.load(inp)

    nsys_dataToPlot = nsys.process_data_for_plots(nsys.ncclList)
    anlyt_dataToPlot = analyticalProfile.process_data_for_plots(analyticalProfile.dataList)

    """commonFunctions.plot_time_domain(
        3,
        dataX=[anlyt_dataToPlot["time_points"]],
        dataY=[
            anlyt_dataToPlot["comm_series_status"],
            [
                anlyt_dataToPlot["dp_comm_series_status"],
                anlyt_dataToPlot["pp_comm_series_status"],
                anlyt_dataToPlot["tp_comm_series_status"],
            ],
            anlyt_dataToPlot["dataVolume"],
        ],
        xLabel=["Timestamp (ns)"],
        yLabel=["on/off", "on/off", "MB"],
        pltTitles=[
            "AD_Communication steps",
            "AD_Individual Parallelism",
            "AD_Data Volume",
        ],
        showLabels=[False, False, True],
        seriesName=[
            "Overall communication",
            ["Data parallel", "Pipeline parallel", "Tensor Parallel"],
            "Data Volume",
        ],
    )

    commonFunctions.plot_time_domain(
        3,
        dataX=[nsys_dataToPlot["time_points"]],
        dataY=[
            nsys_dataToPlot["comm_series_status"],
            nsys_dataToPlot["large_comm_status"],
            nsys_dataToPlot["dataVolume_list"],
        ],
        xLabel=["Timestamp (ns)"],
        yLabel=["on/off", "on/off", "MB"],
        pltTitles=[
            "NSYS_Communication steps",
            "NSYS_Model Data transfers",
            "NSYS_Model Bytes transferred",
        ],
        showLabels=[False, False, True],
        seriesName=[
            "Communication steps",
            "Model Specific communication steps",
            "Data Volume",
        ],
    )"""

    # skipNsys = 32 # 8 lines * 2 (comm/comp) * 2 vals per data point
    # skipAnalyticsal = 122*2
    skipNsys = 0
    skipAnalyticsal = 0
    toSave = commonFunctions.plot_time_domain(
        2,
        dataX=[
            nsys_dataToPlot["time_points"][skipNsys:],
            anlyt_dataToPlot["time_points"][skipAnalyticsal:],
        ],
        dataY=[
            nsys_dataToPlot["dataVolume_list"][skipNsys:],
            anlyt_dataToPlot["dataVolume"][skipAnalyticsal:],
        ],
        xLabel=["Timestamp (ns)"],
        yLabel=["MB", "MB"],
        pltTitles=[
            "NSYS_Model Bytes transferred",
            "ANalytical_Model Bytes transferred",
        ],
        showLabels=[True, True],
        seriesName=[
            "Nsys Data Volume",
            "Analytical Data Volume",
        ],
        share_xaxis=False,
    )

    # Save figure data in csv?

    saveFigureAndData(
        pickleDIr,
        "nsys_vs_ad_dataVolume",
        dataX=[
            nsys_dataToPlot["time_points"][skipNsys:],
            anlyt_dataToPlot["time_points"][skipAnalyticsal:],
        ],
        dataY=[
            nsys_dataToPlot["dataVolume_list"][skipNsys:],
            anlyt_dataToPlot["dataVolume"][skipAnalyticsal:],
        ],
        header=[
            ["Nsys profile", "Data Volume","x_ns","y_MB"],
            ["AD profile", "Data Volume","x_ns","y_MB"],
        ],
        figHandle=toSave,
    )

    commonFunctions.display_plots()
